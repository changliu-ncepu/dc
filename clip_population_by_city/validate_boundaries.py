#!/usr/bin/env python3
"""
边界数据预验证脚本

检查城市边界GeoJSON文件的有效性：
- 几何类型检测（Point/LineString vs Polygon/MultiPolygon）
- 文件大小验证
- 坐标范围验证
- 生成验证报告
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
import sys


# 坐标范围常数
MIN_LON, MAX_LON = -180, 180
MIN_LAT, MAX_LAT = -90, 90

# 亚洲区域大致范围（用于预过滤）
ASIA_BBOX = {
    'min_lon': 60,
    'max_lon': 150,
    'min_lat': 5,
    'max_lat': 55
}


class BoundaryValidator:
    """边界验证器"""

    def __init__(self, boundaries_dir: str):
        self.boundaries_dir = Path(boundaries_dir)
        self.results: List[Dict] = []

    def validate_file_size(self, file_path: Path) -> Tuple[bool, str]:
        """
        验证文件大小

        Returns:
            (is_valid, message)
        """
        size = file_path.stat().st_size
        if size < 1024:  # 小于1KB
            return False, f"文件过小 ({size} bytes)"
        return True, f"{size / 1024:.1f} KB"

    def validate_geometry(self, geojson: dict) -> Tuple[bool, str, str]:
        """
        验证几何类型

        Returns:
            (is_valid, geom_type, message)
        """
        if 'features' not in geojson or not geojson['features']:
            return False, 'Unknown', "无效的GeoJSON：缺少features"

        feature = geojson['features'][0]
        geometry = feature.get('geometry', {})
        geom_type = geometry.get('type', 'Unknown')

        if geom_type in ['Polygon', 'MultiPolygon']:
            return True, geom_type, f"有效几何类型: {geom_type}"
        elif geom_type == 'Point':
            return False, geom_type, f"无效几何类型: Point (需要面状边界)"
        elif geom_type == 'LineString':
            return False, geom_type, f"无效几何类型: LineString (需要面状边界)"
        else:
            return False, geom_type, f"未知几何类型: {geom_type}"

    def validate_coordinates(self, geojson: dict) -> Tuple[bool, str]:
        """
        验证坐标范围

        Returns:
            (is_valid, message)
        """
        feature = geojson['features'][0]
        geometry = feature.get('geometry', {})
        geom_type = geometry.get('type')
        coordinates = geometry.get('coordinates', [])

        try:
            min_lon, max_lon, min_lat, max_lat = self._extract_bbox(geom_type, coordinates)
        except Exception as e:
            return False, f"坐标解析失败: {e}"

        # 检查坐标范围
        if min_lon < MIN_LON or max_lon > MAX_LON:
            return False, f"经度超出范围: [{min_lon:.2f}, {max_lon:.2f}]"
        if min_lat < MIN_LAT or max_lat > MAX_LAT:
            return False, f"纬度超出范围: [{min_lat:.2f}, {max_lat:.2f}]"

        # 检查是否在亚洲区域内
        in_asia = self._check_in_asia(min_lon, max_lon, min_lat, max_lat)
        if not in_asia:
            return False, f"不在亚洲区域内: bbox=[{min_lon:.2f},{min_lat:.2f},{max_lon:.2f},{max_lat:.2f}]"

        return True, f"有效坐标范围: [{min_lon:.2f}, {min_lat:.2f}, {max_lon:.2f}, {max_lat:.2f}]"

    def _extract_bbox(self, geom_type: str, coordinates) -> Tuple[float, float, float, float]:
        """从几何对象提取边界框"""
        all_coords = []

        if geom_type == 'Point':
            all_coords = [coordinates]
        elif geom_type == 'LineString':
            all_coords = coordinates
        elif geom_type == 'Polygon':
            # Polygon的第一个环是外环
            all_coords = coordinates[0]
        elif geom_type == 'MultiPolygon':
            # MultiPolygon的第一个多边形的第一个环
            all_coords = coordinates[0][0]
        else:
            raise ValueError(f"未知几何类型: {geom_type}")

        lons = [c[0] for c in all_coords]
        lats = [c[1] for c in all_coords]

        return min(lons), max(lons), min(lats), max(lats)

    def _check_in_asia(self, min_lon: float, max_lon: float, min_lat: float, max_lat: float) -> bool:
        """检查边界框是否与亚洲区域相交"""
        # 检查是否有重叠
        return not (max_lon < ASIA_BBOX['min_lon'] or min_lon > ASIA_BBOX['max_lon'] or
                    max_lat < ASIA_BBOX['min_lat'] or min_lat > ASIA_BBOX['max_lat'])

    def validate_file(self, file_path: Path) -> Dict:
        """验证单个文件"""
        result = {
            'city': file_path.stem,
            'file': file_path.name,
            'valid': True,
            'issues': []
        }

        # 1. 文件大小检查
        size_valid, size_msg = self.validate_file_size(file_path)
        result['file_size'] = size_msg
        if not size_valid:
            result['valid'] = False
            result['issues'].append(size_msg)

        # 2. 读取GeoJSON
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                geojson = json.load(f)
        except Exception as e:
            result['valid'] = False
            result['issues'].append(f"JSON解析失败: {e}")
            return result

        # 3. 几何类型检查
        geom_valid, geom_type, geom_msg = self.validate_geometry(geojson)
        result['geometry_type'] = geom_type
        if not geom_valid:
            result['valid'] = False
            result['issues'].append(geom_msg)

        # 4. 坐标范围检查
        if geom_type in ['Polygon', 'MultiPolygon', 'Point']:
            coord_valid, coord_msg = self.validate_coordinates(geojson)
            result['coordinates'] = coord_msg
            if not coord_valid:
                result['valid'] = False
                result['issues'].append(coord_msg)

        return result

    def validate_all(self) -> None:
        """验证所有边界文件"""
        geojson_files = sorted(self.boundaries_dir.glob('*.geojson'))

        if not geojson_files:
            print(f"错误: 在 {self.boundaries_dir} 中未找到 .geojson 文件")
            return

        print(f"找到 {len(geojson_files)} 个边界文件...")

        for file_path in geojson_files:
            result = self.validate_file(file_path)
            self.results.append(result)

    def generate_report(self, output_path: str = None) -> None:
        """生成验证报告"""
        if output_path is None:
            output_path = self.boundaries_dir / 'boundary_validation_report.txt'

        output_path = Path(output_path)

        valid_count = sum(1 for r in self.results if r['valid'])
        invalid_count = len(self.results) - valid_count

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("城市边界数据验证报告\n")
            f.write("=" * 70 + "\n\n")

            f.write(f"总计: {len(self.results)} 个城市\n")
            f.write(f"有效: {valid_count} 个\n")
            f.write(f"无效: {invalid_count} 个\n\n")

            # 无效文件详情
            if invalid_count > 0:
                f.write("-" * 70 + "\n")
                f.write("无效文件详情:\n")
                f.write("-" * 70 + "\n\n")

                for result in self.results:
                    if not result['valid']:
                        f.write(f"城市: {result['city']}\n")
                        f.write(f"  文件: {result['file']}\n")
                        f.write(f"  几何类型: {result.get('geometry_type', 'N/A')}\n")
                        f.write(f"  文件大小: {result.get('file_size', 'N/A')}\n")
                        f.write(f"  问题:\n")
                        for issue in result['issues']:
                            f.write(f"    - {issue}\n")
                        f.write("\n")

            # Point几何城市列表（需要修复）
            point_cities = [r['city'] for r in self.results
                          if r.get('geometry_type') == 'Point']
            if point_cities:
                f.write("-" * 70 + "\n")
                f.write("需要修复的城市 (Point几何类型):\n")
                f.write("-" * 70 + "\n\n")
                f.write("以下城市的边界为点几何，需要替换为面状边界:\n\n")
                for city in point_cities:
                    f.write(f"  - {city}\n")
                f.write("\n")
                f.write("建议数据源:\n")
                f.write("  1. GADM: https://gadm.org/\n")
                f.write("  2. Natural Earth: https://www.naturalearthdata.com/\n")
                f.write("  3. 或手动绘制边界\n\n")

            # 有效文件列表
            if valid_count > 0:
                f.write("-" * 70 + "\n")
                f.write("有效文件列表:\n")
                f.write("-" * 70 + "\n\n")
                for result in self.results:
                    if result['valid']:
                        f.write(f"  {result['city']} ({result.get('geometry_type', 'N/A')})\n")

        print(f"\n报告已生成: {output_path}")
        print(f"  有效: {valid_count}, 无效: {invalid_count}")

        # 同时生成JSON格式的报告，便于程序读取
        json_path = output_path.with_suffix('.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'total': len(self.results),
                'valid': valid_count,
                'invalid': invalid_count,
                'valid_cities': [r['city'] for r in self.results if r['valid']],
                'invalid_cities': [r['city'] for r in self.results if not r['valid']],
                'point_geometries': point_cities,
                'details': self.results
            }, f, indent=2, ensure_ascii=False)
        print(f"  JSON报告: {json_path}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='验证城市边界GeoJSON文件')
    parser.add_argument('-d', '--dir', default='city_boundaries',
                       help='边界文件目录 (默认: city_boundaries)')
    parser.add_argument('-o', '--output', default=None,
                       help='输出报告路径 (默认: city_boundaries/boundary_validation_report.txt)')

    args = parser.parse_args()

    if not os.path.isdir(args.dir):
        print(f"错误: 目录不存在: {args.dir}")
        sys.exit(1)

    validator = BoundaryValidator(args.dir)
    validator.validate_all()
    validator.generate_report(args.output)

    # 返回退出码
    invalid_count = sum(1 for r in validator.results if not r['valid'])
    sys.exit(0 if invalid_count == 0 else 1)


if __name__ == '__main__':
    main()
