import os
import re
import json
import subprocess
import tempfile
import shutil
import glob
import logging
import yaml
import sys
import uuid # 导入 uuid 库以生成唯一标识符
from flask import Flask, request, Response

# --- ADMET-AI 相关的导入 ---
import argparse
import numpy
import torch
from admet_ai.admet_model import ADMETModel

app = Flask(__name__)
# 提高日志级别以便捕获更多细节，同时在文件中记录
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("boltz_debug.log"), logging.StreamHandler(sys.stdout)])

# --- PyTorch 模型加载的修补程序 ---
try:
    if tuple(map(int, torch.__version__.split('+')[0].split('.'))) >= (2, 6, 0):
        logging.info("PyTorch version >= 2.6.0 detected. Patching torch.serialization to allow required globals.")
        from torch.serialization import add_safe_globals
        add_safe_globals([
            argparse.Namespace,
            numpy.core.multiarray._reconstruct,
            numpy.ndarray,
            numpy.dtype,
            numpy.dtypes.Float64DType
        ])
        logging.info("Successfully patched torch.serialization.")
except Exception as e:
    logging.warning(f"Failed to patch torch.serialization: {e}. ADMET-AI model might fail to load.")

# --- 辅助函数：将蛋白质序列和配体信息格式化为Boltz YAML所需结构 ---
def _create_boltz_yaml_data(systems_data):
    sequences_list = []
    for system_info in systems_data:
        sequences_list.append({
            'protein': {
                'id': 'A',
                'sequence': system_info['sequence']
            },
            'ligand': {
                'id': 'B',
                'smiles': system_info.get('smiles', 'C')
            },
            'task': 'affinity'
        })
    return {
        'version': 1,
        'sequences': sequences_list
    }

# --- 辅助函数：解析上游的reinvent结果 ---
def parse_reinvent_results_with_protein(data):
    smiles_list = []
    protein_sequence = data.get("protein_sequence", None)
    reinvent_results = data.get("reinvent_top_6_results", [])
    for result in reinvent_results:
        smiles = result.get("SMILES")
        if smiles:
            smiles_list.append(smiles)
    return smiles_list, protein_sequence

# ====================================================================
# 关键修改点：在应用启动时只加载一次 ADMET 模型
# 这可以显著提高性能并避免因重复加载而引起的潜在错误
# ====================================================================
try:
    logging.info("Loading ADMET-AI model...")
    admet_model = ADMETModel()
    logging.info("ADMET-AI model loaded successfully.")
except Exception as e:
    logging.critical(f"Failed to load ADMET-AI model at startup: {e}. Exiting.")
    sys.exit(1)


@app.route('/predict-boltz', methods=['POST'])
def predict_boltz_endpoint():
    request_id = str(uuid.uuid4()) # 为每次请求生成一个唯一的 ID
    logging.info(f"[{request_id}] Received a new request for /predict-boltz.")
    
    # 确保所有临时文件和目录都已初始化为 None
    temp_boltz_yaml_path = None
    temp_boltz_output_dir = None

    try:
        raw_data = request.get_json()
        logging.debug(f"[{request_id}] Received raw JSON data: {json.dumps(raw_data)[:500]}...")
        
        if 'data_content' not in raw_data or not isinstance(raw_data['data_content'], str):
            error_message = 'Missing or invalid "data_content" field in the request body.'
            logging.warning(f"[{request_id}] {error_message}")
            return Response(json.dumps({'error': error_message}), mimetype='application/json', status=400)
            
        try:
            data = json.loads(raw_data['data_content'])
        except json.JSONDecodeError as e:
            error_message = f'Failed to parse JSON string from "data_content": {e}.'
            logging.warning(f"[{request_id}] {error_message}")
            return Response(json.dumps({'error': error_message}), mimetype='application/json', status=400)

        smiles_list, protein_sequence = parse_reinvent_results_with_protein(data)

        if not smiles_list or not protein_sequence:
            error_message = 'Missing "reinvent_top_6_results" or "protein_sequence" inside the "data_content" JSON.'
            logging.warning(f"[{request_id}] {error_message}")
            return Response(json.dumps({'error': error_message}),
                            mimetype='application/json', status=400)

        all_boltz_results = []
        for i, smiles in enumerate(smiles_list):
            try:
                # 每次迭代都确保路径是唯一的
                unique_prefix = f"boltz-run-{request_id}-{i}"
                temp_boltz_output_dir = tempfile.mkdtemp(prefix=unique_prefix)
                
                system_info = [{'smiles': smiles, 'sequence': protein_sequence}]
                logging.info(f"[{request_id}] Step 1: Formatting data for Boltz YAML for SMILES {i+1}/{len(smiles_list)}: {smiles}...")
                boltz_yaml_data = _create_boltz_yaml_data(system_info)

                with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml', prefix=unique_prefix, encoding='utf-8') as temp_boltz_yaml_file:
                    yaml.dump(boltz_yaml_data, temp_boltz_yaml_file, sort_keys=False, default_flow_style=False, allow_unicode=True)
                    temp_boltz_yaml_path = temp_boltz_yaml_file.name

                boltz_command = [
                    'boltz', 'predict', temp_boltz_yaml_path,
                    '--use_msa_server',
                    '--out_dir', temp_boltz_output_dir
                ]

                logging.info(f"[{request_id}] Executing Boltz command for smiles {i+1}: {' '.join(boltz_command)} with timeout=1200")
                
                try:
                    process = subprocess.run(boltz_command, capture_output=True, text=True, check=True, timeout=1200)
                    logging.debug(f"[{request_id}] Boltz stdout: {process.stdout}")
                    logging.debug(f"[{request_id}] Boltz stderr: {process.stderr}")
                except subprocess.CalledProcessError as e:
                    error_message = f"[{request_id}] Boltz command failed for SMILES '{smiles}'. Return code: {e.returncode}. Error: {e.stderr}"
                    raise ValueError(error_message)
                except subprocess.TimeoutExpired as e:
                    error_message = f"[{request_id}] Boltz command timed out for SMILES '{smiles}' after {e.timeout} seconds. Error: {e.stderr}"
                    raise ValueError(error_message)

                confidence_file_paths = glob.glob(os.path.join(temp_boltz_output_dir, '**', 'confidence_*.json'), recursive=True)
                confidence_data = {}
                if not confidence_file_paths:
                    logging.warning(f"[{request_id}] No confidence JSON file found for SMILES '{smiles}'.")
                else:
                    try:
                        with open(confidence_file_paths[0], 'r', encoding='utf-8') as f:
                            confidence_data = json.load(f)
                    except (IOError, json.JSONDecodeError) as e:
                        logging.error(f"[{request_id}] Failed to read or parse confidence JSON file '{confidence_file_paths[0]}': {e}")
                        confidence_data = {"error": f"Failed to parse confidence file: {e}"}

                pdb_file_paths = glob.glob(os.path.join(temp_boltz_output_dir, '**', '*.pdb'), recursive=True)
                pdb_content = {}
                if not pdb_file_paths:
                    logging.warning(f"[{request_id}] No PDB files found for SMILES '{smiles}'.")
                else:
                    for pdb_path in pdb_file_paths:
                        filename = os.path.basename(pdb_path)
                        try:
                            with open(pdb_path, 'r', encoding='utf-8') as f:
                                pdb_content[filename] = f.read()
                        except IOError as e:
                            logging.error(f"[{request_id}] Failed to read PDB file '{pdb_path}': {e}")
                            pdb_content[filename] = f"Error reading file: {e}"

                all_boltz_results.append({
                    "SMILES": smiles,
                    "boltz_scores": confidence_data,
                    "pdb_content": pdb_content
                })

            except ValueError as e:
                logging.error(e)
                all_boltz_results.append({"SMILES": smiles, "error": str(e)})
            except Exception as e:
                error_message = f"[{request_id}] An unexpected error occurred during Boltz prediction for SMILES '{smiles}': {e}"
                logging.error(error_message, exc_info=True)
                all_boltz_results.append({"SMILES": smiles, "error": error_message})
            finally:
                if temp_boltz_yaml_path and os.path.exists(temp_boltz_yaml_path):
                    os.remove(temp_boltz_yaml_path)
                if temp_boltz_output_dir and os.path.exists(temp_boltz_output_dir):
                    shutil.rmtree(temp_boltz_output_dir)
                temp_boltz_yaml_path = None
                temp_boltz_output_dir = None

        logging.info(f"[{request_id}] Step 2: Running local ADMET prediction...")
        # ====================================================================
        # 关键修改点：不再重新创建 ADMETModel 实例，而是使用全局预加载的实例
        # ====================================================================
        admet_results_df = admet_model.predict(smiles_list)
        admet_results_json = admet_results_df.to_dict('records')

        final_result = {
            "original_input": data,
            "boltz_predictions": all_boltz_results,
            "admet_results": admet_results_json
        }

        logging.info(f"[{request_id}] Boltz and ADMET predictions complete. Returning full JSON results.")
        response = Response(json.dumps(final_result, ensure_ascii=False, indent=2), mimetype='application/json', status=200)
        response.headers['Access-Control-Allow-Origin'] = '*'
        return response

    except Exception as e:
        error_message = f'[{request_id}] An unexpected error occurred in /predict-boltz: {str(e)}'
        logging.error(f"[{request_id}] Unexpected error in /predict-boltz: {error_message}", exc_info=True)
        response = Response(json.dumps({'error': error_message}, ensure_ascii=False, indent=2),
                            mimetype='application/json', status=500)
        response.headers['Access-Control-Allow-Origin'] = '*'
        return response

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8010)