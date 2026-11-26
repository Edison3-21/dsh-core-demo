from pathlib import Path

import pandas as pd

from src.config import CLEANED_DIR, DATA_DIR, ROOT
from src.log import log


def resolve_data_file(file_path: str) -> Path:
    """只允许访问项目 data 目录下的文件，防止读到 .env 等敏感文件。"""
    file_path = str(file_path or "").strip()
    if not file_path:
        raise ValueError("文件路径不能为空。")

    path = Path(file_path)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()

    data_root = DATA_DIR.resolve()
    if path != data_root and data_root not in path.parents:
        raise ValueError("只能访问项目 data 目录下的文件，例如 data/sample/dirty_movies.csv。")
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在：{file_path}")
    return path


def read_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="gbk")
    if suffix == ".xlsx":
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError("只支持 csv、xlsx、json 文件。")


def load_dataframe(file_path: str) -> pd.DataFrame:
    return read_file(resolve_data_file(file_path))


def profile_data(file_path: str) -> str:
    """查看数据质量：行列数、字段类型、缺失值、重复行、前 5 行。"""
    df = load_dataframe(file_path)

    lines = [
        f"文件：{file_path}",
        f"形状：{len(df)} 行 x {len(df.columns)} 列",
        f"重复行：{df.duplicated().sum()} 行",
    ]

    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        lines.append("缺失值：无")
    else:
        lines.append("缺失值：" + "，".join(f"{col} {n} 个" for col, n in missing.items()))

    lines.append("字段类型：")
    for col in df.columns:
        lines.append(f"  - {col}：{df[col].dtype}")

    preview = df.head(5).to_string(index=False)
    if len(preview) > 2000:
        preview = preview[:2000] + "..."
    lines.append("前 5 行：")
    lines.append(preview)
    return "\n".join(lines)


def build_output_path(source: Path, output_name: str) -> Path:
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    if output_name:
        name = Path(str(output_name)).name
        if not name or name in (".", ".."):
            name = f"{source.stem}_cleaned.csv"
        elif Path(name).suffix.lower() != ".csv":
            name += ".csv"
    else:
        name = f"{source.stem}_cleaned.csv"
    return CLEANED_DIR / name


def clean_data(file_path: str, output_name: str = "", fill_missing: bool = True,
               drop_first_rows: int = 0, strip_units: bool = True,
               rename_columns: dict = None) -> str:
    """做基础清洗：去空行空列、去重、去空格、自动转数值、填充缺失。"""
    source = resolve_data_file(file_path)
    df = read_file(source)

    before_rows, before_cols = len(df), len(df.columns)

    # 有些网页表格会把表头拆成多行，先跳过前 N 行
    drop_first_rows = max(0, int(drop_first_rows or 0))
    if drop_first_rows:
        df = df.iloc[drop_first_rows:].reset_index(drop=True)

    # 把不好理解的列名改成有意义的名称，例如 氣溫.1 -> 最高氣溫
    rename_columns = rename_columns if isinstance(rename_columns, dict) else {}
    renamed = []
    if rename_columns:
        mapping = {str(old): str(new) for old, new in rename_columns.items()}
        renamed = [f"{old} -> {new}" for old, new in mapping.items() if old in df.columns]
        df = df.rename(columns=mapping)

    # 文本列去掉首尾空格，只有空格的单元格按缺失值处理
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(lambda x: (x.strip() or None) if isinstance(x, str) else x)

    empty_rows = int(df.isna().all(axis=1).sum())
    empty_cols = int(df.isna().all(axis=0).sum())
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")

    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # 看起来像数字的文本列（例如 "455,000"）自动转成数值
    converted = []
    for col in df.columns:
        if not pd.api.types.is_string_dtype(df[col]):
            continue
        text = df[col].astype("string")
        if strip_units:
            for unit in ("°C", "°c", "℃", "%"):
                text = text.str.replace(unit, "", regex=False)
        text = text.str.replace(",", "", regex=False).str.strip()
        nums = pd.to_numeric(text, errors="coerce")
        if nums.notna().sum() >= max(1, df[col].notna().sum() * 0.8):
            df[col] = nums
            converted.append(col)

    # 数值列用中位数填充，文本列用“未知”填充
    filled = []
    if fill_missing:
        for col in df.columns:
            if not df[col].isna().any():
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                value = df[col].median()
                if pd.isna(value):
                    value = 0
                df[col] = df[col].fillna(value)
                filled.append(f"{col} -> {value:g}（中位数）")
            else:
                df[col] = df[col].fillna("未知")
                filled.append(f"{col} -> 未知")

    output_path = build_output_path(source, output_name)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    lines = [f"清洗完成：{before_rows} 行 x {before_cols} 列 -> {len(df)} 行 x {len(df.columns)} 列"]
    if drop_first_rows:
        lines.append(f"跳过前 {drop_first_rows} 行（表头残留）")
    if renamed:
        lines.append("重命名列：" + "；".join(renamed))
    lines += [
        f"删除重复行：{duplicate_count} 行",
        f"删除空行：{empty_rows} 行，删除空列：{empty_cols} 列",
    ]
    lines.append("转为数值的列：" + ("、".join(converted) if converted else "无"))
    lines.append("填充缺失：" + ("；".join(filled) if filled else "无"))
    lines.append(f"输出文件：{output_path.relative_to(ROOT).as_posix()}")

    preview = df.head(5).to_string(index=False)
    if len(preview) > 2000:
        preview = preview[:2000] + "..."
    lines.append("清洗后前 5 行：")
    lines.append(preview)

    log(f"[清洗] 已保存 {output_path}", "debug")
    return "\n".join(lines)


profile_definition = {
    "type": "function",
    "function": {
        "name": "profile-data",
        "description": "查看本地数据文件的质量：行列数、字段类型、缺失值、重复行、前 5 行。文件必须在 data 目录下。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "文件路径，例如 data/sample/dirty_movies.csv"}
            },
            "required": ["file_path"],
        },
    },
}

clean_definition = {
    "type": "function",
    "function": {
        "name": "clean-data",
        "description": "清洗 data 目录下的数据文件：可跳过表头残留行、去空行空列、去重、去首尾空格、去掉常见单位并转数值、填充缺失，结果保存到 data/cleaned/。",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "要清洗的文件路径，例如 data/raw/xxx.csv"},
                "output_name": {"type": "string", "description": "输出文件名，可不填，默认在原文件名后加 _cleaned"},
                "fill_missing": {"type": "boolean", "description": "是否填充缺失值，默认 true"},
                "drop_first_rows": {"type": "integer", "description": "先跳过前 N 行，适合表头被拆成多行的情况，默认 0"},
                "strip_units": {"type": "boolean", "description": "转数值前去掉 °C、℃、% 等单位，默认 true"},
                "rename_columns": {
                    "type": "object",
                    "description": "重命名列，例如 {\"氣溫\": \"最低氣溫\", \"氣溫.1\": \"最高氣溫\"}，可不填",
                    "additionalProperties": {"type": "string"},
                },
            },
            "required": ["file_path"],
        },
    },
}

DATA_TOOL_DEFINITIONS = [profile_definition, clean_definition]
DATA_TOOL_MAP = {
    "profile-data": profile_data,
    "clean-data": clean_data,
}
