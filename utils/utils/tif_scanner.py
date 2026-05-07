#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TIF文件扫描工具模块

提供递归扫描目录中TIF文件的功能，被validate_tif.py和resize_tif.py共享使用。
"""

from pathlib import Path
from typing import List


class TifFileScanner:
    """扫描指定目录及其子目录中的所有TIF文件"""

    def scan(self, root_dir: str) -> List[str]:
        """
        扫描目录，返回所有TIF文件的绝对路径列表

        Args:
            root_dir: 根目录路径

        Returns:
            TIF文件路径列表（已排序）

        Raises:
            ValueError: 当目录不存在时
        """
        root_path = Path(root_dir)
        if not root_path.exists():
            raise ValueError(f"目录不存在: {root_dir}")

        tif_files = set()
        for file in root_path.rglob("*"):
            if file.suffix.lower() in {'.tif', '.tiff'}:
                tif_files.add(str(file.resolve()))

        return sorted(tif_files)

    def scan_with_relative_paths(self, root_dir: str) -> List[tuple[str, str]]:
        """
        扫描目录，返回所有TIF文件的绝对路径和相对路径

        Args:
            root_dir: 根目录路径

        Returns:
            (绝对路径, 相对路径) 元组列表（已排序）
        """
        root_path = Path(root_dir).resolve()
        if not root_path.exists():
            raise ValueError(f"目录不存在: {root_dir}")

        results = []
        for file in root_path.rglob("*"):
            if file.suffix.lower() in {'.tif', '.tiff'}:
                abs_path = str(file)
                rel_path = str(file.relative_to(root_path))
                results.append((abs_path, rel_path))

        return sorted(results, key=lambda x: x[0])
