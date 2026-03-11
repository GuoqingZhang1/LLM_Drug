import subprocess
import os
import re
import json
import tempfile
import shutil
import glob
import logging
import toml
import csv
from flask import Flask, request, Response

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Reinvent 预训练模型路径 (已固定) ---
# 您希望使用的 Reinvent prior 模型的固定路径。
prior_model_path = "/public/home/zhanggq/REINVENT/REINVENT4-main/priors/reinvent.prior"

# --- 辅助函数：生成 Reinvent TOML 配置字符串 ---
def _generate_reinvent_toml(prior_model_path, mol_smiles, base_dir):
    """根据给定的参数生成 Reinvent 的 TOML 配置字符串。"""
    
    toml_config_str = f"""
run_type = "staged_learning"
device = "cuda:0"
tb_logdir = "tb_logs"
json_out_config = "_staged_learning.json"

[parameters]
summary_csv_prefix = "staged_learning"
use_checkpoint = false
purge_memories = false
prior_file = "{prior_model_path}"
agent_file = "{prior_model_path}"
batch_size = 64
unique_sequences = true
randomize_smiles = true
tb_isim = false

[learning_strategy]
type = "dap"
sigma = 128
rate = 0.0001

[diversity_filter]
type = "IdenticalMurckoScaffold"
bucket_size = 25
minscore = 0.4
minsimilarity = 0.4
penalty_multiplier = 0.5

[[stage]]
chkpt_file = 'stage1.chkpt'
termination = "simple"
max_score = 0.6
min_steps = 25
max_steps = 100

[stage.scoring]
type = "geometric_mean"

[[stage.scoring.component]]
[stage.scoring.component.custom_alerts]
[[stage.scoring.component.custom_alerts.endpoint]]
name = "Unwanted SMARTS"
weight = 0.79
params.smarts = ["[*;r8]", "[#8][#8]", "[#6;+]", "[#16][#16]", "[#7;!n][S;!$(S(=O)=O)]"]

[[stage.scoring.component]]
[stage.scoring.component.MolecularWeight]
[[stage.scoring.component.MolecularWeight.endpoint]]
name = "Molecular weight"
weight = 0.342
transform.type = "double_sigmoid"
transform.high = 500.0
transform.low = 200.0
transform.coef_div = 500.0
transform.coef_si = 20.0
transform.coef_se = 20.0
"""
    return toml_config_str

# --- 辅助函数：解析数据并返回SMILES、序列和可选活性 ---
def parse_chembl_data(data_string):
    parsed_systems = []
    entry_pattern = re.compile(r'---\s*ID:\s*(\d+)\s*\n(.*?)(?=\n---\s*ID:|\Z)', re.DOTALL)
    matches = list(entry_pattern.finditer(data_string))

    if not matches:
        entry_content = data_string.strip()
        matches = [re.match(r'(.*)', entry_content, re.DOTALL)]
    
    for match in matches:
        if isinstance(match, re.Match):
            entry_content = match.group(0).strip()
            id_match = re.search(r'CHEMBL(\d+)', entry_content)
            current_id = id_match.group(1) if id_match else "N/A"
        else:
            current_id = match.group(1)
            entry_content = match.group(2).strip()
            
        smiles_match = re.search(r'CHEMBL\d+[\s\S]+?([^\s]+)[\s\S]+RDKit\s+2D', entry_content, re.DOTALL)
        smiles = smiles_match.group(1).strip() if smiles_match else None
        protein_sequence_match = re.search(r'SINGLE PROTEIN[\s\xa0]+([A-Z]+)[\s\xa0]+P\d+', entry_content)
        protein_sequence = protein_sequence_match.group(1).strip() if protein_sequence_match else None
        
        activity_value = None
        activity_unit = None
        activity_type = None
        activity_match = re.search(r'(\d+\.?\d*)\s*(nM|uM|mM|M)\s*(IC50|Ki|Kd)', entry_content, re.IGNORECASE)
        if activity_match:
            activity_value = float(activity_match.group(1))
            activity_unit = activity_match.group(2).lower()
            activity_type = activity_match.group(3).lower()

        if smiles and protein_sequence:
            system_info = {
                'id': f'{current_id}',
                'smiles': smiles,
                'sequence': protein_sequence
            }
            if activity_value is not None:
                system_info['activity'] = {
                    'value': activity_value,
                    'unit': activity_unit,
                    'type': activity_type
                }
            parsed_systems.append(system_info)
        else:
            logging.warning(f"Failed to parse SMILES or Protein Sequence for ID {current_id}. Smiles found: {smiles}, Sequence found: {protein_sequence}. Content start: {entry_content[:200]}...")
    return parsed_systems

# --- API 端点 ---
@app.route('/run-reinvent', methods=['GET', 'POST'])
def run_reinvent_endpoint():
    if request.method == 'GET':
        return Response(json.dumps({'message': 'This endpoint accepts POST requests for Reinvent task. Please send JSON with "data_content".'}),
                        mimetype='application/json', status=200)

    try:
        data = request.get_json()
        logging.info(f"Received raw JSON data for /run-reinvent: {json.dumps(data)[:500]}...")

        # 从输入中解析 data_content
        data_content = None
        if isinstance(data, dict) and 'data_content' in data:
            data_content = data.get('data_content')
        elif isinstance(data, dict) and 'content' in data and isinstance(data['content'], dict) and '0' in data['content']:
            data_content = data['content'].get('0')

        if not data_content or not isinstance(data_content, str) or not data_content.strip():
            return Response(json.dumps({'error': 'Missing or invalid "data_content" in request body. Expected direct "data_content" or encapsulated {"content": {"0": "data_content"}}.'}),
                            mimetype='application/json', status=400)
        
        # 解析 SMILES 和蛋白质序列
        parsed_systems_info = parse_chembl_data(data_content)
        
        if not parsed_systems_info:
             return Response(json.dumps({'error': 'No valid ligand-protein systems could be parsed from the provided data_content. Please check the format.'}),
                            mimetype='application/json', status=400)
        
        # 只使用第一个解析出的 SMILES 和蛋白质序列
        mol_smiles = parsed_systems_info[0]['smiles']
        protein_sequence = parsed_systems_info[0]['sequence']

        # 创建临时工作目录
        temp_work_dir = tempfile.mkdtemp()
        logging.info(f"Created temporary work directory: {temp_work_dir}")

        # 设置配置文件和日志文件路径
        config_file_name = "reinvent_config.toml"
        config_file_path = os.path.join(temp_work_dir, config_file_name)
        log_file_name = "reinvent_run.log"

        logging.info("Step 1: Generating Reinvent TOML config...")
        toml_config_str = _generate_reinvent_toml(prior_model_path, mol_smiles, temp_work_dir)

        # 写入配置文件
        with open(config_file_path, "w") as f:
            f.write(toml_config_str)
        logging.info(f"Generated temporary Reinvent config file: {config_file_path}")

        logging.info("Step 2: Running Reinvent task...")
        try:
            command = ["reinvent", "-l", log_file_name, config_file_name]
            logging.info(f"Executing command: {' '.join(command)} in directory: {temp_work_dir}")
            
            process = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                cwd=temp_work_dir,
                timeout=1800
            )
            logging.info(f"Reinvent process exited with return code: {process.returncode}")

            result_file_path = os.path.join(temp_work_dir, "staged_learning_1.csv")
            if not os.path.exists(result_file_path):
                raise FileNotFoundError(f"Reinvent did not produce the expected result file: {result_file_path}")
            
            logging.info("Step 3: Parsing Reinvent results and getting top 6 records...")
            reinvent_results = []
            with open(result_file_path, 'r', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                reinvent_results = list(reader)
            
            score_key = None
            for key in reinvent_results[0].keys():
                if 'score' in key.lower():
                    score_key = key
                    break
            
            if not score_key:
                raise KeyError("Could not find a score column in the Reinvent output. Check the CSV file headers.")
            
            sorted_results = sorted(reinvent_results, key=lambda x: float(x[score_key]), reverse=True)
            top_6_results = sorted_results[:6]

            final_result = {
                "original_input_smiles": mol_smiles,
                "protein_sequence": protein_sequence, # 新增字段
                "prior_model_path": prior_model_path,
                "reinvent_top_6_results": top_6_results
            }
            
            logging.info("Reinvent task complete. Returning top 6 JSON results.")
            response = Response(json.dumps(final_result, ensure_ascii=False, indent=2), mimetype='application/json', status=200)
            return response

        except subprocess.CalledProcessError as e:
            error_message = f"Reinvent command failed with return code {e.returncode}. Stderr: {e.stderr}"
            logging.error(f"Error in /run-reinvent (Reinvent step): {error_message}")
            return Response(json.dumps({'error': error_message}, ensure_ascii=False, indent=2),
                            mimetype='application/json', status=500)
        except subprocess.TimeoutExpired:
            error_message = "Reinvent command timed out. Please check the `reinvent` logs for details."
            logging.error(f"Error in /run-reinvent (Timeout): {error_message}")
            return Response(json.dumps({'error': error_message}, ensure_ascii=False, indent=2),
                            mimetype='application/json', status=500)

    except Exception as e:
        error_message = f'An unexpected error occurred in /run-reinvent: {str(e)}'
        logging.error(f"Unexpected error in /run-reinvent: {error_message}", exc_info=True)
        response = Response(json.dumps({'error': error_message}, ensure_ascii=False, indent=2),
                            mimetype='application/json', status=500)
        return response
    finally:
        if 'temp_work_dir' in locals() and os.path.exists(temp_work_dir):
            shutil.rmtree(temp_work_dir)
            logging.info(f"Cleaned up temporary directory: {temp_work_dir}")

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8011)