import pandas as pd
import sqlite3
from tqdm import tqdm
import numpy as np
import re
import random

def export_to_txt(db_path, output_file='chembl_data.txt', sample_size=100000, batch_size=10000):
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        print("获取符合条件的activity_id列表...")
        id_query = """
        SELECT DISTINCT act.activity_id
        FROM molecule_dictionary md
        JOIN compound_structures cs ON md.molregno = cs.molregno
        LEFT JOIN activities act ON md.molregno = act.molregno
        LEFT JOIN assays a ON act.assay_id = a.assay_id
        LEFT JOIN target_dictionary td ON a.tid = td.tid
        LEFT JOIN target_components tc ON td.tid = tc.tid
        LEFT JOIN component_sequences comps ON tc.component_id = comps.component_id
        LEFT JOIN drug_indication di ON md.molregno = di.molregno
        WHERE act.standard_value IS NOT NULL
        AND td.target_type = 'SINGLE PROTEIN'
        """
        cursor.execute(id_query)
        all_ids = [row[0] for row in cursor.fetchall()]
        
        if len(all_ids) > sample_size:
            sampled_ids = random.sample(all_ids, sample_size)
        else:
            sampled_ids = all_ids
            sample_size = len(all_ids)
        
        print(f"总记录数: {len(all_ids):,}, 随机抽取: {sample_size:,}条")
        
        # 修正聚合查询
        base_query = """
        SELECT
            md.chembl_id AS compound_chembl_id,
            md.pref_name AS compound_name,
            cs.canonical_smiles AS smiles,
            cs.molfile AS molfile_3d,
            GROUP_CONCAT(DISTINCT act.standard_value) AS activity_value,
            GROUP_CONCAT(DISTINCT act.standard_units) AS activity_units,
            GROUP_CONCAT(DISTINCT act.standard_type) AS activity_type,
            GROUP_CONCAT(DISTINCT td.chembl_id) AS target_chembl_id,
            GROUP_CONCAT(DISTINCT td.pref_name) AS target_name,
            GROUP_CONCAT(DISTINCT comps.accession) AS uniprot_id,
            MAX(comps.sequence) AS protein_sequence,
            GROUP_CONCAT(DISTINCT di.mesh_heading) AS disease_name,
            GROUP_CONCAT(DISTINCT di.efo_id) AS disease_ontology_id,
            td.target_type AS target_type
        FROM
            molecule_dictionary md
        JOIN compound_structures cs ON md.molregno = cs.molregno
        JOIN activities act ON md.molregno = act.molregno
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN target_dictionary td ON a.tid = td.tid
        JOIN target_components tc ON td.tid = tc.tid
        JOIN component_sequences comps ON tc.component_id = comps.component_id
        LEFT JOIN drug_indication di ON md.molregno = di.molregno
        WHERE act.activity_id IN ({})
        GROUP BY md.chembl_id
        """
        
        with open(output_file, 'w', encoding='utf-8') as f:
            columns = [
                "compound_chembl_id", "compound_name", "smiles", "molfile_3d",
                "activity_value", "activity_units", "activity_type",
                "target_chembl_id", "target_name", "target_type",
                "protein_sequence", "uniprot_id",
                "disease_name", "disease_ontology_id"
            ]
            f.write("\t".join(columns) + "\n")
            
            for i in tqdm(range(0, sample_size, batch_size), desc="导出进度"):
                batch_ids = sampled_ids[i:i+batch_size]
                id_placeholders = ','.join(['?'] * len(batch_ids))
                query = base_query.format(id_placeholders)
                
                df = pd.read_sql_query(query, conn, params=batch_ids)
                df = df.fillna('')
                
                for _, row in df.iterrows():
                    # 处理换行符问题
                    molfile = row['molfile_3d'].replace('\n', '\\n').replace('\t', ' ') if row['molfile_3d'] else ''
                    
                    # 处理聚合字段中的逗号分隔符（替换为管道符）
                    activity_value = str(row['activity_value']).replace(',', '|') if row['activity_value'] else ''
                    activity_units = str(row['activity_units']).replace(',', '|') if row['activity_units'] else ''
                    activity_type = str(row['activity_type']).replace(',', '|') if row['activity_type'] else ''
                    target_chembl_id = str(row['target_chembl_id']).replace(',', '|') if row['target_chembl_id'] else ''
                    target_name = str(row['target_name']).replace(',', '|') if row['target_name'] else ''
                    uniprot_id = str(row['uniprot_id']).replace(',', '|') if row['uniprot_id'] else ''
                    disease_name = str(row['disease_name']).replace(',', '|') if row['disease_name'] else ''
                    disease_ontology_id = str(row['disease_ontology_id']).replace(',', '|') if row['disease_ontology_id'] else ''
                    
                    # 处理蛋白质序列中的特殊字符
                    protein_sequence = str(row['protein_sequence']).replace('\n', ' ').replace('\t', ' ') if row['protein_sequence'] else ''
                    
                    # 构建行 - 使用制表符分隔
                    line = "\t".join([
                        str(row['compound_chembl_id']),
                        str(row['compound_name']),
                        str(row['smiles']),
                        molfile,
                        activity_value,
                        activity_units,
                        activity_type,
                        target_chembl_id,
                        target_name,
                        str(row['target_type']),
                        protein_sequence,
                        uniprot_id,
                        disease_name,
                        disease_ontology_id
                    ])
                    
                    # 移除整行中的换行符（保留制表符分隔符）
                    line = line.replace('\n', ' ').replace('\r', ' ')
                    f.write(line + "\n")
        
        print(f"\n成功导出 {sample_size} 条随机样本到 {output_file}")
        
    except Exception as e:
        print("发生错误：", e)
        import traceback
        traceback.print_exc()
    finally:
        if 'conn' in locals():
            conn.close()

# 示例用法
if __name__ == "__main__":
    db_path = '/public/home/ruanhj/.data/chembl/35/data/chembl_35/chembl_35_sqlite/chembl_35.db'
    export_to_txt(
        db_path=db_path,
        output_file='chembl_knowledgeDB.txt',
        sample_size=100000,
        batch_size=10000
    )