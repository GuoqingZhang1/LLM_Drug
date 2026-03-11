import requests
import os
import time
import random
import pandas as pd
from Bio.PDB import PDBList
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

# 配置参数
OUTPUT_DIR = "/public/home/ruanhj/pdb_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_TXT = os.path.join("PDB_knowledgeDB.txt")  # 精简知识库文件

# 1. PDB数据下载函数
def download_pdb_data(pdb_id, output_dir):
    """下载PDB数据并返回文件路径"""
    try:
        pdbl = PDBList()
        # 下载mmCIF格式文件
        cif_path = pdbl.retrieve_pdb_file(
            pdb_id,
            pdir=output_dir,
            file_format="mmCif",  # 使用mmCif格式
            overwrite=True
        )
        print(f"下载完成: {cif_path}")
        return cif_path
    except Exception as e:
        print(f"下载失败: {str(e)}")
        return None

# 2. 从CIF文件中提取关键信息
def extract_essential_info(cif_path):
    """从CIF文件中提取蛋白质预测所需的关键信息"""
    try:
        # 使用MMCIF2Dict获取元数据
        cif_dict = MMCIF2Dict(cif_path)
        pdb_id = os.path.basename(cif_path).split('.')[0].upper()
        
        # 1. 提取基本元数据
        metadata = {
            'PDB_ID': pdb_id,
            'Method': cif_dict.get('_exptl.method', ['N/A'])[0],
            'Resolution': cif_dict.get('_refine.ls_d_res_high', ['N/A'])[0],
            'Release_Date': cif_dict.get('_pdbx_database_status.recvd_initial_deposition_date', ['N/A'])[0],
            'Title': cif_dict.get('_struct.title', ['N/A'])[0]
        }
        
        # 2. 提取序列信息
        sequences = []
        if '_entity_poly.pdbx_strand_id' in cif_dict and '_entity_poly.pdbx_seq_one_letter_code' in cif_dict:
            for i in range(len(cif_dict['_entity_poly.pdbx_strand_id'])):
                chain_list = cif_dict['_entity_poly.pdbx_strand_id'][i].split(',')
                seq = cif_dict['_entity_poly.pdbx_seq_one_letter_code'][i]
                
                # 清理序列字符串
                seq = seq.replace('\n', '').replace(' ', '').replace(';', '')
                
                for chain in chain_list:
                    chain_id = chain.strip()
                    sequences.append(f"{chain_id}:{seq}")
        
        metadata['Chains'] = ";".join(sequences) if sequences else "N/A"
        
        # 3. 提取二级结构信息
        secondary_structures = []
        if '_struct_conf.conf_type_id' in cif_dict:
            for i in range(len(cif_dict['_struct_conf.conf_type_id'])):
                ss_type = cif_dict['_struct_conf.conf_type_id'][i]
                beg_chain = cif_dict['_struct_conf.beg_label_asym_id'][i]
                end_chain = cif_dict['_struct_conf.end_label_asym_id'][i]
                
                # 确保起始和结束链相同
                if beg_chain != end_chain:
                    continue
                
                try:
                    beg_seq = int(cif_dict['_struct_conf.beg_label_seq_id'][i])
                    end_seq = int(cif_dict['_struct_conf.end_label_seq_id'][i])
                except (ValueError, TypeError):
                    continue
                
                if beg_seq <= end_seq:
                    secondary_structures.append(f"{ss_type[:1]}{beg_chain}:{beg_seq}-{end_seq}")
        
        metadata['Secondary_Structures'] = ";".join(secondary_structures) if secondary_structures else "N/A"
        
        # 4. 获取UniProt映射
        uniprot_ids = get_uniprot_ids(pdb_id)
        metadata['UniProt_IDs'] = ";".join(uniprot_ids) if uniprot_ids else "N/A"
        
        return metadata
    
    except Exception as e:
        print(f"提取信息失败: {str(e)}")
        return {
            'PDB_ID': os.path.basename(cif_path).split('.')[0].upper(),
            'Error': str(e)
        }

def get_uniprot_ids(pdb_id):
    """使用PDBe API获取PDB的UniProt映射"""
    api_url = f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pdb_id.lower()}"
    
    try:
        response = requests.get(api_url, timeout=5)
        response.raise_for_status()
        data = response.json()
        
        if not data:
            return []
        
        # 主键是小写的PDB ID
        pdb_key = pdb_id.lower()
        if pdb_key not in data:
            return []
        
        uniprot_ids = set()
        uniprot_mappings = data[pdb_key].get("UniProt", {})
        for uniprot_id in uniprot_mappings.keys():
            uniprot_ids.add(uniprot_id)
        
        return list(uniprot_ids)
    
    except Exception as e:
        print(f"PDBe API错误: {e}")
        return []

# 3. 批量处理函数
def build_knowledge_base(pdb_ids, output_path):
    """构建蛋白质预测知识库"""
    # 定义字段名
    field_names = [
        'PDB_ID', 
        'Method', 
        'Resolution', 
        'Release_Date',
        'Title',
        'Chains',
        'Secondary_Structures',
        'UniProt_IDs'
    ]
    
    # 创建结果列表
    knowledge_data = []
    
    # 处理每个PDB结构
    for i, pdb_id in enumerate(pdb_ids):
        print(f"\n处理 {pdb_id.upper()} ({i+1}/{len(pdb_ids)})")
        
        try:
            # 1. 下载PDB数据
            cif_path = download_pdb_data(pdb_id, OUTPUT_DIR)
            if not cif_path:
                print("下载失败，跳过处理")
                continue
            
            # 2. 提取关键信息
            pdb_info = extract_essential_info(cif_path)
            
            # 3. 添加到知识库
            knowledge_data.append(pdb_info)
            
            # 避免请求过快
            time.sleep(0.5)
        except Exception as e:
            print(f"处理 {pdb_id} 时出错: {str(e)}")
            knowledge_data.append({'PDB_ID': pdb_id, 'Error': str(e)})
    
    # 保存为TXT文件
    df = pd.DataFrame(knowledge_data)
    
    # 确保只包含预定字段
    final_fields = [f for f in field_names if f in df.columns]
    df = df[final_fields]
    
    # 保存为TXT（制表符分隔）
    df.to_csv(output_path, sep='\t', index=False)
    print(f"\n蛋白质预测知识库已保存到: {output_path}")
    return df

# 示例用法
if __name__ == "__main__":
    pdbl = PDBList()
    
    # 获取所有 PDB IDs
    all_pdb_ids = pdbl.get_all_entries()
    
    # 随机选择100个PDB ID进行处理（实际使用时可以调整数量）
    target_pdbs = random.sample(all_pdb_ids, min(10000,len(all_pdb_ids)))
    
    # 构建知识库
    knowledge_df = build_knowledge_base(target_pdbs, OUTPUT_TXT)
    
    # # 打印前几行预览
    # print("\n知识库预览:")
    # print(knowledge_df.head())