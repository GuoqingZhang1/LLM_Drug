import pandas as pd
import numpy as np

def clean_value(value):
    """标准化缺失值和特殊字符"""
    if pd.isna(value):
        return "N/A"
    # 清理换行符和多余空格
    str_val = str(value).strip().replace('\n', ' ').replace('\t', ' ')
    return str_val if str_val != '' else "N/A"

def main():
    input_path = "/public/home/ruanhj/.data/BindingDB_All.tsv"
    output_path = "/public/home/ruanhj/BindingDB_knowledgeDB.txt"
    
    # 1. 读取 TSV 文件
    print(f"开始读取文件: {input_path}")
    df = pd.read_csv(input_path, sep='\t')
    print(f"原始数据集大小: {df.shape[0]} 行, {df.shape[1]} 列")
    
    # 2. 仅保留目标字段（严格匹配列名）
    required_columns = [
        'BindingDB Reactant_set_id',
        'Ligand SMILES',
        'PDB ID(s) for Ligand-Target Complex',
        'Ki (nM)',
        'IC50 (nM)',
        'Kd (nM)',
        'EC50 (nM)',
        'BindingDB Target Chain Sequence 1',
        'PDB ID(s) of Target Chain 1',
        'UniProt (SwissProt) Primary ID of Target Chain 1'
    ]
    
    # 确保所有需要的列都存在
    available_columns = [col for col in required_columns if col in df.columns]
    missing_columns = set(required_columns) - set(available_columns)
    
    if missing_columns:
        print(f"警告: 数据集中缺少以下列: {', '.join(missing_columns)}")
    
    df_filtered = df[available_columns].copy()
    print(f"筛选后数据集大小: {df_filtered.shape[0]} 行, {df_filtered.shape[1]} 列")
    
    # 3. 随机抽取10,000条数据
    sample_size = min(200000, len(df_filtered))
    if len(df_filtered) > sample_size:
        # 设置随机种子以确保可重复性
        np.random.seed(42)
        df_sampled = df_filtered.sample(n=sample_size, random_state=42)
        print(f"随机抽取 {sample_size} 条数据")
    else:
        df_sampled = df_filtered
        print(f"数据集大小不足，使用全部 {len(df_filtered)} 条数据")
    
    # 4. 应用清理函数到所有字段
    df_sampled = df_sampled.applymap(clean_value)
    
    # 5. 保存抽样后的数据
    df_sampled.to_csv(
        output_path,
        sep='\t',       # 制表符分隔
        index=False,    # 不保存索引
        quoting=False,  # 禁用引号
        encoding='utf-8'
    )
    print(f"处理完成! 数据已保存到: {output_path}")
    print(f"最终数据集大小: {df_sampled.shape[0]} 行, {df_sampled.shape[1]} 列")

if __name__ == "__main__":
    main()