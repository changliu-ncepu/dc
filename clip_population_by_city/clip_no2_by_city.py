#!/usr/bin/env python3
"""
NO2遥感数据城市裁剪脚本

功能:
- 使用GeoJSON城市边界裁剪NetCDF遥感数据
- 按城市和年份组织输出GeoTIFF文件
- 计算并保存NO2浓度统计指标
- 支持断点续传

依赖:
- xarray, rioxarray (NetCDF处理)
- geopandas (GeoJSON边界处理)
- rasterio (GeoTIFF输出)
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import warnings

import numpy as np
import xarray as xr
import rioxarray  # noqa: F401 - 注册rio扩展
import geopandas as gpd
from tqdm import tqdm

warnings.filterwarnings('ignore', category=UserWarning)


# 配置日志
def setup_logger(log_dir: Path) -> logging.Logger:
    """设置日志记录器"""
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger('no2_clipper')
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


class NO2Clipper:
    """NO2数据裁剪处理器"""

    # 亚洲区域边界框（用于预过滤）
    ASIA_BBOX = {
        'min_lon': 60,
        'max_lon': 150,
        'min_lat': 5,
        'max_lat': 55
    }

    # NO2浓度合理范围（ppb）
    NO2_MIN = 0
    NO2_MAX = 100

    def __init__(self,
                 no2_dir: str,
                 boundaries_dir: str,
                 output_dir: str,
                 resume: bool = True):
        """
        初始化裁剪器

        Args:
            no2_dir: NO2 NetCDF文件目录
            boundaries_dir: 城市边界GeoJSON目录
            output_dir: 输出目录
            resume: 是否断点续传
        """
        self.no2_dir = Path(no2_dir)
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

    def get_netcdf_files(self) -> List[Path]:
        """获取所有NetCDF文件，按年份排序"""
        files = sorted(self.no2_dir.glob('OMI_downscaled-inferred_surface_no2_asia_*.nc'))
        return files

    def extract_year_from_filename(self, filepath: Path) -> int:
        """从文件名提取年份"""
        # 文件名格式: OMI_downscaled-inferred_surface_no2_asia_2005.nc
        name = filepath.stem
        year_str = name.split('_')[-1]
        return int(year_str)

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

            # 确保有CRS
            if gdf.crs is None:
                gdf = gdf.set_crs('EPSG:4326')
                self.logger.info(f"{city}: 设置CRS为EPSG:4326")

            # 转换到WGS84
            if gdf.crs != 'EPSG:4326':
                gdf = gdf.to_crs('EPSG:4326')

            # 检查几何类型
            geom_type = gdf.geometry.iloc[0].geom_type
            if geom_type not in ['Polygon', 'MultiPolygon']:
                self.logger.warning(f"{city}: 跳过无效几何类型: {geom_type}")
                return None

            # 检查是否在亚洲区域内
            bbox = gdf.total_bounds  # minx, miny, maxx, maxy
            if not self._check_in_asia(bbox):
                self.logger.info(f"{city}: 跳过（不在亚洲区域内）")
                return None

            return gdf

        except Exception as e:
            self.logger.error(f"{city}: 加载边界失败: {e}")
            return None

    def _check_in_asia(self, bbox: np.ndarray) -> bool:
        """检查边界框是否与亚洲区域相交"""
        minx, miny, maxx, maxy = bbox
        return not (maxx < self.ASIA_BBOX['min_lon'] or
                    minx > self.ASIA_BBOX['max_lon'] or
                    maxy < self.ASIA_BBOX['min_lat'] or
                    miny > self.ASIA_BBOX['max_lat'])

    def detect_nodata_value(self, da: xr.DataArray) -> Optional[float]:
        """
        检测NoData值

        优先级:
        1. 检查 _FillValue 属性
        2. 检查 missing_value 属性
        3. 使用范围检测兜底

        Args:
            da: xarray DataArray

        Returns:
            NoData值或None
        """
        # 检查属性
        nodata = da.attrs.get('_FillValue')
        if nodata is not None:
            return float(nodata)

        nodata = da.attrs.get('missing_value')
        if nodata is not None:
            return float(nodata)

        # 使用范围检测（假设合理范围外的值为NoData）
        # 这里返回None，让调用者处理
        return None

    def is_valid_nodata(self, value: float, nodata_value: Optional[float] = None) -> bool:
        """
        判断是否为NoData值

        Args:
            value: 数据值
            nodata_value: NoData值（如果已知）

        Returns:
            True if NoData
        """
        if nodata_value is not None and np.isclose(value, nodata_value):
            return True

        # 范围检测
        if value < self.NO2_MIN or value > self.NO2_MAX:
            return True

        if np.isnan(value):
            return True

        return False

    def clip_no2_for_city_year(self,
                               city: str,
                               year: int,
                               da: xr.DataArray,
                               boundary_gdf: gpd.GeoDataFrame,
                               nodata_value: Optional[float] = None,
                               lon_2d: Optional[xr.DataArray] = None,
                               lat_2d: Optional[xr.DataArray] = None) -> Optional[Dict]:
        """
        为单个城市裁剪单年的NO2数据

        对于curvilinear grid（2D坐标），使用边界框裁剪和坐标掩码

        Args:
            city: 城市名称
            year: 年份
            da: NO2数据DataArray
            boundary_gdf: 城市边界GeoDataFrame
            nodata_value: NoData值
            lon_2d: 2D经度坐标数组（如果有）
            lat_2d: 2D纬度坐标数组（如果有）

        Returns:
            处理结果字典，失败返回None
        """
        output_path = self.clipped_dir / city / f'{year}.tif'

        # 检查断点续传
        if self.resume and output_path.exists():
            try:
                # 验证文件完整性
                import rasterio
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
            # 获取城市边界框
            bbox = boundary_gdf.total_bounds  # minx, miny, maxx, maxy
            minx, miny, maxx, maxy = bbox

            # 扩展边界框以确保覆盖整个城市（加一点缓冲）
            buffer = 0.1  # 约10km
            minx -= buffer
            miny -= buffer
            maxx += buffer
            maxy += buffer

            if lon_2d is not None and lat_2d is not None:
                # 对于curvilinear grid，使用坐标掩码方法
                # 1. 先基于边界框进行粗筛选
                lon_min, lon_max = lon_2d.min().values, lon_2d.max().values
                lat_min, lat_max = lat_2d.min().values, lat_2d.max().values

                # 检查数据是否覆盖城市区域
                if (maxx < lon_min or minx > lon_max or
                    maxy < lat_min or miny > lat_max):
                    self.logger.info(f"{city} {year}: 超出数据范围")
                    return None

                # 2. 创建2D坐标掩码
                # 需要找到lon_2d和lat_2d与da对应的维度
                # lon_2d维度是(latdim, dim1)，lat_2d维度是(dim1, londim)
                # da维度是(lat_dim, lon_dim)
                # 需要建立维度映射关系

                # 简化方法：使用xarray where和广播
                # 找到重叠区域的数据索引
                mask = (
                    (lon_2d >= minx) & (lon_2d <= maxx) &
                    (lat_2d >= miny) & (lat_2d <= maxy)
                )

                # 应用掩码裁剪数据
                clipped = da.where(mask, drop=True)

                # 如果裁剪后为空，返回失败
                if clipped.size == 0 or np.all(np.isnan(clipped.values)):
                    self.logger.warning(f"{city} {year}: 裁剪后无数据")
                    return None

            else:
                # 对于常规1D坐标网格，使用rioxarray clip_box
                clipped = da.rio.clip_box(
                    minx=minx,
                    miny=miny,
                    maxx=maxx,
                    maxy=maxy
                )

                # 如果裁剪后为空，返回失败
                if clipped.size == 0:
                    self.logger.warning(f"{city} {year}: 裁剪后无数据")
                    return None

            # 计算统计值（排除NoData）
            valid_data = clipped.values[~np.isnan(clipped.values)]

            # 如果有明确的nodata值，也排除
            if nodata_value is not None:
                valid_data = valid_data[~np.isclose(valid_data, nodata_value)]

            if len(valid_data) > 0:
                stats = {
                    'mean': float(np.mean(valid_data)),
                    'median': float(np.median(valid_data)),
                    'std': float(np.std(valid_data)),
                    'min': float(np.min(valid_data)),
                    'max': float(np.max(valid_data)),
                    'pixel_count': len(valid_data)
                }
            else:
                stats = {
                    'mean': np.nan,
                    'median': np.nan,
                    'std': np.nan,
                    'min': np.nan,
                    'max': np.nan,
                    'pixel_count': 0
                }

            # 写入GeoTIFF（原子写入）
            self._write_geotiff_atomic(clipped, output_path, nodata_value)

            return {
                'status': 'success',
                'stats': stats
            }

        except Exception as e:
            self.logger.error(f"{city} {year}: 裁剪失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _write_geotiff_atomic(self,
                              da: xr.DataArray,
                              output_path: Path,
                              nodata_value: Optional[float] = None) -> None:
        """
        原子写入GeoTIFF文件

        Args:
            da: 数据DataArray
            output_path: 输出路径
            nodata_value: NoData值
        """
        # 创建城市目录
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 临时文件
        tmp_path = output_path.with_suffix('.tif.tmp')

        try:
            # 设置NoData值
            if nodata_value is None:
                nodata_value = -9999.0

            # 写入临时文件
            da.rio.to_raster(
                tmp_path,
                nodata=nodata_value,
                driver='GTiff',
                compress='LZW'
            )

            # 验证文件
            import rasterio
            with rasterio.open(tmp_path) as src:
                _ = src.read(1)

            # 原子重命名
            tmp_path.replace(output_path)

        except Exception as e:
            # 清理临时文件
            if tmp_path.exists():
                tmp_path.unlink()
            raise e

    def _try_import_dask(self) -> bool:
        """检查dask是否可用"""
        try:
            import dask  # noqa: F401
            return True
        except ImportError:
            return False

    def process_year(self, year: int, nc_file: Path, cities: List[str]) -> None:
        """
        处理单一年份的所有城市

        Args:
            year: 年份
            nc_file: NetCDF文件路径
            cities: 城市列表
        """
        self.logger.info(f"开始处理 {year} 年数据...")

        # 加载NetCDF文件
        try:
            # 检查dask是否可用，如果不可用则不使用chunks
            if self._try_import_dask():
                ds = xr.open_dataset(nc_file, chunks='auto')  # 延迟加载（需要dask）
            else:
                ds = xr.open_dataset(nc_file)  # 普通加载（不需要dask）
                self.logger.info(f"{year}: dask未安装，使用普通加载模式")

            # 获取NO2变量（可能在不同数据集中名称不同）
            # 尝试常见的变量名
            no2_var = None
            for var_name in ['no2', 'NO2', 'surface_no2', 'inferred_surface_no2', 'surface_no2_ppb']:
                if var_name in ds.data_vars:
                    no2_var = var_name
                    break

            if no2_var is None:
                # 使用第一个数据变量
                no2_var = list(ds.data_vars.keys())[0]

            self.logger.info(f"{year}: 使用变量 '{no2_var}'")

            # 检查数据变量和坐标的维度名称
            da = ds[no2_var]
            dims = list(da.dims)
            coords = list(ds.coords.keys())
            data_vars = list(ds.data_vars.keys())

            self.logger.info(f"{year}: 数据维度: {dims}, 坐标: {coords[:5]}..., 数据变量: {data_vars[:3]}...")

            # 检查是否有2D坐标变量（curvilinear grid）
            lon_2d = None
            lat_2d = None
            is_curvilinear = False

            if 'LON_CENTER' in data_vars and 'LAT_CENTER' in data_vars:
                is_curvilinear = True
                self.logger.info(f"{year}: 检测到curvilinear grid（2D坐标）")

                # 加载2D坐标
                lon_2d = ds['LON_CENTER'].load()
                lat_2d = ds['LAT_CENTER'].load()

                self.logger.info(f"{year}: LON_CENTER shape: {lon_2d.shape}, dims: {lon_2d.dims}")
                self.logger.info(f"{year}: LAT_CENTER shape: {lat_2d.shape}, dims: {lat_2d.dims}")

            # 对于curvilinear grid，创建1D近似坐标
            if is_curvilinear:
                # curvilinear grid处理：
                # da维度: (lat_dim, lon_dim)，其中 lat_dim=8140, lon_dim=8316
                # lon_2d维度: (latdim, dim1)，其中 latdim=8316, dim1=1
                # lat_2d维度: (dim1, londim)，其中 dim1=1, londim=8140
                # 映射关系：lon_dim <- latdim, lat_dim <- londim

                # 提取1D坐标（去掉dim1维度）
                lon_1d = lon_2d.squeeze(dim='dim1')  # shape: (8316,), dims: ('latdim',)
                lat_1d = lat_2d.squeeze(dim='dim1')  # shape: (8140,), dims: ('londim',)

                # 重命名坐标维度以匹配数据维度
                lon_for_x = lon_1d.rename({'latdim': 'lon_dim'})  # dims: ('lon_dim',)
                lat_for_y = lat_1d.rename({'londim': 'lat_dim'})  # dims: ('lat_dim',)

                # 首先重命名数据维度
                da = da.rename({'lat_dim': 'y', 'lon_dim': 'x'})

                # 重命名坐标维度以匹配新的数据维度名
                lon_for_x_final = lon_for_x.rename({'lon_dim': 'x'})  # dims: ('x',)
                lat_for_y_final = lat_for_y.rename({'lat_dim': 'y'})  # dims: ('y',)

                # 分配坐标（坐标维度与数据维度匹配）
                da = da.assign_coords({
                    'x': lon_for_x_final,
                    'y': lat_for_y_final
                })

                self.logger.info(f"{year}: curvilinear grid已转换为1D坐标")
                self.logger.info(f"{year}: x范围: {da.x.min().values:.2f}-{da.x.max().values:.2f}")
                self.logger.info(f"{year}: y范围: {da.y.min().values:.2f}-{da.y.max().values:.2f}")

            else:
                # 常规1D坐标网格处理
                # 查找并重命名坐标
                lon_coord = None
                lat_coord = None

                for lon_name in ['lon', 'longitude', 'LON', 'LONGITUDE', 'lon_dim']:
                    if lon_name in coords:
                        lon_coord = lon_name
                        break

                for lat_name in ['lat', 'latitude', 'LAT', 'LATITUDE', 'lat_dim']:
                    if lat_name in coords:
                        lat_coord = lat_name
                        break

                if lon_coord and lat_coord:
                    da = da.rename({lon_coord: 'x', lat_coord: 'y'})
                else:
                    # 如果没有找到标准坐标名，尝试从维度名推断
                    self.logger.warning(f"{year}: 无法识别坐标名称，尝试从维度推断")
                    # 智能推断维度类型：纬度->y, 经度->x
                    rename_dict = {}
                    for dim in dims:
                        dim_lower = dim.lower()
                        if any(lat_word in dim_lower for lat_word in ['lat', 'latitude', 'y']):
                            rename_dict[dim] = 'y'
                        elif any(lon_word in dim_lower for lon_word in ['lon', 'longitude', 'x']):
                            rename_dict[dim] = 'x'

                    if rename_dict:
                        da = da.rename(rename_dict)
                        self.logger.info(f"{year}: 维度重命名: {rename_dict}")

            # 确保维度顺序为 (..., 'y', 'x') 以符合rioxarray要求
            if 'y' in da.dims and 'x' in da.dims:
                # 将y和x维度移到最后两个位置，且y在前x在后
                other_dims = [d for d in da.dims if d not in ['y', 'x']]
                new_order = other_dims + ['y', 'x']
                da = da.transpose(*new_order)
                self.logger.info(f"{year}: 维度顺序调整为: {list(da.dims)}")

            # 设置CRS
            da = da.rio.write_crs('EPSG:4326')

            # 检测NoData值
            nodata_value = self.detect_nodata_value(da)
            self.logger.info(f"{year}: NoData值 = {nodata_value}")

        except Exception as e:
            self.logger.error(f"{year}: 加载NetCDF失败: {e}")
            import traceback
            traceback.print_exc()
            return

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

            # 裁剪（对于curvilinear grid不传递2D坐标，使用clip_box方法）
            clip_result = self.clip_no2_for_city_year(
                city, year, da, boundary_gdf, nodata_value,
                lon_2d=None,  # 不使用2D坐标，使用1D近似坐标的clip_box
                lat_2d=None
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
                result.update(clip_result['stats'])
                self.processing_log['completed'] += 1

                # 添加到统计摘要
                summary_row = {
                    'city': city,
                    'year': year,
                    **clip_result['stats']
                }
                self.summary_data.append(summary_row)

            self.processing_log['results'].append(result)

        # 关闭数据集
        ds.close()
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

        # 获取NetCDF文件
        nc_files = self.get_netcdf_files()
        self.logger.info(f"找到 {len(nc_files)} 个NetCDF文件")

        if not nc_files:
            self.logger.error("未找到NetCDF文件")
            return

        # 计算总任务数
        total_tasks = len(cities) * len(nc_files)
        self.processing_log['total_tasks'] = total_tasks
        self.logger.info(f"总任务数: {total_tasks}")

        # 逐年处理
        for nc_file in nc_files:
            year = self.extract_year_from_filename(nc_file)
            self.process_year(year, nc_file, cities)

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
            csv_path = self.output_dir / 'no2_summary.csv'
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            self.logger.info(f"统计摘要已保存: {csv_path}")

            # 也保存为Excel
            try:
                excel_path = self.output_dir / 'no2_summary.xlsx'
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
        description='NO2遥感数据城市裁剪',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理所有城市和年份
  python clip_no2_by_city.py

  # 处理指定城市
  python clip_no2_by_city.py --cities Beijing Shanghai

  # 强制重新处理（覆盖已有文件）
  python clip_no2_by_city.py --no-resume

  # 自定义路径
  python clip_no2_by_city.py --no2-dir NO2_data --boundaries-dir city_boundaries
        """
    )

    parser.add_argument(
        '--no2-dir',
        default='NO2_data',
        help='NO2 NetCDF文件目录 (默认: NO2_data)'
    )
    parser.add_argument(
        '--boundaries-dir',
        default='city_boundaries',
        help='城市边界GeoJSON目录 (默认: city_boundaries)'
    )
    parser.add_argument(
        '--output-dir',
        default='NO2_data',
        help='输出目录 (默认: NO2_data)'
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
    if not os.path.isdir(args.no2_dir):
        print(f"错误: NO2数据目录不存在: {args.no2_dir}")
        return 1

    if not os.path.isdir(args.boundaries_dir):
        print(f"错误: 边界文件目录不存在: {args.boundaries_dir}")
        return 1

    # 创建处理器
    clipper = NO2Clipper(
        no2_dir=args.no2_dir,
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
