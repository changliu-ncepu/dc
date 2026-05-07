#!/usr/bin/env python3
"""
环境验证脚本

测试所有必需的依赖是否正确安装并可用：
- GDAL (rasterio的底层依赖)
- rasterio (栅格数据I/O)
- xarray (NetCDF处理)
- rioxarray (xarray的栅格扩展)
- geopandas (地理数据处理)
- pandas, numpy
- tqdm (进度条)
"""

import sys
from pathlib import Path


def print_section(title: str) -> None:
    """打印分节标题"""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def test_import(module_name: str, display_name: str = None) -> bool:
    """测试导入模块"""
    if display_name is None:
        display_name = module_name

    try:
        module = __import__(module_name)
        version = getattr(module, '__version__', 'Unknown')
        print(f"  [OK] {display_name:20s} (版本: {version})")
        return True
    except ImportError as e:
        print(f"  [FAIL] {display_name:20s} - {e}")
        return False


def test_gdal_functionality() -> bool:
    """测试GDAL核心功能"""
    print_section("GDAL 功能测试")

    try:
        from osgeo import gdal
        print(f"  [OK] GDAL {gdal.__version__}")
        print(f"       数据目录: {gdal.GetConfigOption('GDAL_DATA', '未设置')}")
        return True
    except ImportError as e:
        print(f"  [FAIL] GDAL - {e}")
        return False


def test_rasterio_functionality() -> bool:
    """测试rasterio功能"""
    print_section("rasterio 功能测试")

    try:
        import rasterio
        from rasterio.crs import CRS
        print(f"  [OK] rasterio {rasterio.__version__}")

        # 测试CRS处理
        crs = CRS.from_epsg(4326)
        print(f"  [OK] CRS处理: WGS84 = {crs}")

        # 测试驱动支持
        drivers = rasterio.drivers()
        gtiff_support = 'GTiff' in drivers
        print(f"  [{'OK' if gtiff_support else 'FAIL'}] GeoTIFF驱动支持")

        return gtiff_support
    except Exception as e:
        print(f"  [FAIL] rasterio功能测试失败: {e}")
        return False


def test_xarray_functionality() -> bool:
    """测试xarray功能"""
    print_section("xarray 功能测试")

    try:
        import xarray as xr
        print(f"  [OK] xarray {xr.__version__}")
        return True
    except Exception as e:
        print(f"  [FAIL] xarray功能测试失败: {e}")
        return False


def test_rioxarray_functionality() -> bool:
    """测试rioxarray功能"""
    print_section("rioxarray 功能测试")

    try:
        import rioxarray
        print(f"  [OK] rioxarray {rioxarray.__version__}")

        # 测试扩展是否正确注册
        import xarray as xr
        if hasattr(xr.DataArray, 'rio'):
            print(f"  [OK] xarray.DataArray.rio 扩展已注册")
            return True
        else:
            print(f"  [FAIL] xarray.DataArray.rio 扩展未注册")
            return False
    except Exception as e:
        print(f"  [FAIL] rioxarray功能测试失败: {e}")
        return False


def test_geopandas_functionality() -> bool:
    """测试geopandas功能"""
    print_section("geopandas 功能测试")

    try:
        import geopandas as gpd
        print(f"  [OK] geopandas {gpd.__version__}")
        return True
    except Exception as e:
        print(f"  [FAIL] geopandas功能测试失败: {e}")
        return False


def test_file_access() -> bool:
    """测试数据文件访问"""
    print_section("数据文件检查")

    all_ok = True

    # 检查NO2数据目录
    no2_dir = Path('NO2_data')
    if no2_dir.exists():
        nc_files = list(no2_dir.glob('*.nc'))
        if nc_files:
            print(f"  [OK] NO2数据目录: {len(nc_files)} 个NetCDF文件")
            # 显示第一个文件信息
            first_file = nc_files[0]
            size_mb = first_file.stat().st_size / (1024 * 1024)
            print(f"       示例: {first_file.name} ({size_mb:.1f} MB)")
        else:
            print(f"  [WARN] NO2数据目录存在但无NetCDF文件")
            all_ok = False
    else:
        print(f"  [WARN] NO2数据目录不存在")
        all_ok = False

    # 检查边界数据目录
    boundaries_dir = Path('city_boundaries')
    if boundaries_dir.exists():
        geojson_files = list(boundaries_dir.glob('*.geojson'))
        if geojson_files:
            print(f"  [OK] 城市边界目录: {len(geojson_files)} 个GeoJSON文件")
        else:
            print(f"  [WARN] 城市边界目录存在但无GeoJSON文件")
            all_ok = False
    else:
        print(f"  [WARN] 城市边界目录不存在")
        all_ok = False

    return all_ok


def test_netcdf_reading() -> bool:
    """测试NetCDF文件读取"""
    print_section("NetCDF 读取测试")

    no2_dir = Path('NO2_data')
    nc_files = list(no2_dir.glob('*.nc'))
    if not nc_files:
        print(f"  [SKIP] 无NetCDF文件可测试")
        return False

    try:
        import xarray as xr
        test_file = nc_files[0]

        print(f"  测试文件: {test_file.name}")
        with xr.open_dataset(test_file) as ds:
            print(f"  [OK] 成功打开NetCDF文件")
            print(f"       维度: {list(ds.dims.keys())}")
            print(f"       变量: {list(ds.data_vars.keys())}")
            print(f"       坐标: {list(ds.coords.keys())}")

            # 检查2D坐标数组
            if 'LON_CENTER' in ds.coords and 'LAT_CENTER' in ds.coords:
                print(f"  [OK] 检测到2D坐标数组 (卫星扫描网格)")
                lon_shape = ds.coords['LON_CENTER'].shape
                lat_shape = ds.coords['LAT_CENTER'].shape
                print(f"       经度形状: {lon_shape}, 纬度形状: {lat_shape}")

        return True
    except Exception as e:
        print(f"  [FAIL] NetCDF读取测试失败: {e}")
        return False


def test_geojson_reading() -> bool:
    """测试GeoJSON文件读取"""
    print_section("GeoJSON 读取测试")

    boundaries_dir = Path('city_boundaries')
    geojson_files = list(boundaries_dir.glob('*.geojson'))
    if not geojson_files:
        print(f"  [SKIP] 无GeoJSON文件可测试")
        return False

    try:
        import geopandas as gpd
        test_file = geojson_files[0]

        print(f"  测试文件: {test_file.name}")
        gdf = gpd.read_file(test_file)
        print(f"  [OK] 成功读取GeoJSON文件")
        print(f"       CRS: {gdf.crs}")
        print(f"       几何类型: {gdf.geometry.iloc[0].geom_type}")
        print(f"       要素数: {len(gdf)}")

        return True
    except Exception as e:
        print(f"  [FAIL] GeoJSON读取测试失败: {e}")
        return False


def check_memory() -> bool:
    """检查可用内存"""
    print_section("内存检查")

    try:
        import psutil
        mem = psutil.virtual_memory()
        available_gb = mem.available / (1024 ** 3)
        total_gb = mem.total / (1024 ** 3)

        print(f"  总内存: {total_gb:.1f} GB")
        print(f"  可用内存: {available_gb:.1f} GB")

        if available_gb >= 4:
            print(f"  [OK] 内存充足 (推荐 >= 4GB)")
            return True
        else:
            print(f"  [WARN] 内存可能不足，处理大数据时可能有问题")
            return False
    except ImportError:
        print(f"  [INFO] psutil未安装，跳过内存检查")
        print(f"         安装: pip install psutil")
        return None


def main() -> int:
    """主函数"""
    print("\n" + "=" * 60)
    print("  NO2数据处理 - 环境验证")
    print("=" * 60)

    results = {}

    # 模块导入测试
    print_section("模块导入测试")
    results['numpy'] = test_import('numpy')
    results['pandas'] = test_import('pandas')
    results['xarray'] = test_import('xarray')
    results['rasterio'] = test_import('rasterio')
    results['rioxarray'] = test_import('rioxarray')
    results['geopandas'] = test_import('geopandas')
    results['tqdm'] = test_import('tqdm')
    results['scipy'] = test_import('scipy')

    # 功能测试
    results['gdal'] = test_gdal_functionality()
    results['rasterio_func'] = test_rasterio_functionality()
    results['xarray_func'] = test_xarray_functionality()
    results['rioxarray_func'] = test_rioxarray_functionality()
    results['geopandas_func'] = test_geopandas_functionality()

    # 数据文件测试
    results['file_access'] = test_file_access()
    results['netcdf_read'] = test_netcdf_reading()
    results['geojson_read'] = test_geojson_reading()

    # 内存检查
    mem_result = check_memory()
    if mem_result is not None:
        results['memory'] = mem_result

    # 汇总
    print_section("测试汇总")
    passed = sum(1 for v in results.values() if v is True)
    failed = sum(1 for v in results.values() if v is False)
    total = len(results)

    print(f"\n  通过: {passed}/{total}")
    print(f"  失败: {failed}/{total}")

    if failed == 0:
        print(f"\n  [SUCCESS] 所有测试通过！环境配置正确。")
        print(f"\n  下一步:")
        print(f"    1. 运行 python validate_boundaries.py 验证边界数据")
        print(f"    2. 运行 python clip_no2_by_city.py 开始裁剪处理")
        return 0
    else:
        print(f"\n  [WARNING] 部分测试失败，请检查依赖安装。")
        print(f"\n  安装建议:")
        print(f"    conda install -c conda-forge gdal rasterio geopandas xarray rioxarray")
        print(f"    pip install tqdm pandas scipy")
        return 1


if __name__ == '__main__':
    sys.exit(main())
