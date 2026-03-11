# -*- coding: utf-8 -*-
from flask import Flask, render_template, request, jsonify, flash, url_for
from ragflow_sdk import RAGFlow
import os
import sqlite3
from datetime import datetime
import json
import logging
import threading

app = Flask(__name__)
app.secret_key = os.urandom(24)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==== RAGFlow 配置 ====
YOUR_API_KEY = "ragflow-RmMmJiMTU0NDg1ZjExZjA5NWRlMDI0Mm"
YOUR_BASE_URL = "http://10.128.3.38:9380"
AGENT_ID = "2f5fa84666b111f0b39d0242ac140006"
CHAT_AGENT_ID = "ed5c5c1078bb11f0bac20242ac140006"

try:
    rag_object = RAGFlow(api_key=YOUR_API_KEY, base_url=YOUR_BASE_URL)
    agent_instance = rag_object.list_agents(id=AGENT_ID)[0]
    chat_agent_instance = rag_object.list_agents(id=CHAT_AGENT_ID)[0]
    logging.info("RAGFlow clients and agent instances initialized successfully.")
except Exception as e:
    logging.error(f"Failed to initialize RAGFlow: {e}")
    agent_instance = None
    chat_agent_instance = None

# ==== SQLite 数据库配置 ====
DATABASE = 'search_history.db'

def init_db():
    """Initializes the database and performs schema migration."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    # 1. 创建表（如果不存在）
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS search_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT NOT NULL,
            preview TEXT,
            content TEXT,
            status TEXT DEFAULT 'pending',
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # 2. 数据库迁移：检查并添加 'status' 列（如果不存在）
    try:
        cursor.execute("SELECT status FROM search_results LIMIT 1")
    except sqlite3.OperationalError:
        logging.warning("Missing 'status' column in search_results table. Adding it now.")
        cursor.execute("ALTER TABLE search_results ADD COLUMN status TEXT DEFAULT 'completed'")
        logging.info("Successfully added 'status' column.")
    
    conn.commit()
    conn.close()

def get_db_connection():
    """Gets a database connection."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

# 确保数据库在应用启动时初始化
with app.app_context():
    init_db()

@app.route('/')
def home():
    conn = get_db_connection()
    results = conn.execute('SELECT * FROM search_results ORDER BY timestamp DESC').fetchall()
    conn.close()
    
    # 将 sqlite3.Row 对象转换为可修改的字典
    processed_results = []
    for res in results:
        res_dict = dict(res)
        res_dict['time'] = datetime.strptime(res_dict['timestamp'], '%Y-%m-%d %H:%M:%S').strftime('%H:%M')
        processed_results.append(res_dict)
    
    return render_template('search.html', results=processed_results)

@app.route('/history')
def history():
    conn = get_db_connection()
    results = conn.execute('SELECT * FROM search_results ORDER BY timestamp DESC').fetchall()
    conn.close()
    return render_template('history.html', results=results)

@app.route('/result/<int:id>')
def result_page(id):
    conn = get_db_connection()
    result = conn.execute('SELECT * FROM search_results WHERE id = ?', (id,)).fetchone()
    conn.close()

    if result is None:
        return "Result not found", 404

    try:
        content = json.loads(result['content']) if result['content'] else {}
    except json.JSONDecodeError as e:
        logging.error(f"Failed to decode JSON content for result ID {id}: {e}")
        content = {}

    reinvent_results = content.get('reinvent_results', None)
    boltz_predictions = content.get('boltz_predictions', None)
    admet_results = content.get('admet_results', None)
    
    original_smiles = content.get('original_input', {}).get('smiles_list', None)
    current_smiles = original_smiles[0] if original_smiles and isinstance(original_smiles, list) else None
    
    timestamp = result['timestamp'] if result else 'N/A'

    return render_template(
        'result.html',
        result_id=id,
        query=result['query'],
        reinvent_results=reinvent_results,
        boltz_predictions=boltz_predictions,
        admet_results=admet_results,
        current_smiles=current_smiles,
        timestamp=timestamp
    )

@app.route('/api/search', methods=['POST'])
def handle_search():
    data = request.json
    smiles_list = data.get('smiles_list', [])
    query_text = data.get('query_text', '')

    if not smiles_list and not query_text:
        return jsonify({'error': 'Either smiles_list or query_text is required'}), 400

    if agent_instance is None:
        return jsonify({'error': 'Agent is not initialized'}), 500

    try:
        question = ""
        if smiles_list:
            question = f"What are the reinvent, boltz, and admet results for SMILES: {smiles_list}"
        else:
            question = f"What are the reinvent, boltz, and admet results for query: {query_text}"

        full_content_str = agent_instance.ask(question=question)
        
        preview_text = full_content_str[:150] + '...' if len(full_content_str) > 150 else full_content_str
        
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO search_results (query, preview, content, status) VALUES (?, ?, ?, ?)',
            (query_text, preview_text, full_content_str, 'completed')
        )
        new_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        logging.info(f"New search result stored with ID: {new_id}")
        return jsonify({
            'success': True,
            'message': 'Search completed successfully',
            'result_id': new_id,
            'title': query_text,
            'time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

    except Exception as e:
        logging.error(f"Search API failed: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    conn = get_db_connection()
    results = conn.execute('SELECT id, query, timestamp, status FROM search_results ORDER BY timestamp DESC').fetchall()
    conn.close()
    
    history_list = [
        {'id': row['id'], 'query': row['query'], 'time': row['timestamp'], 'status': row['status']}
        for row in results
    ]
    return jsonify({'history': history_list})

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handles chat messages and returns responses from the chat agent."""
    user_message = request.json.get('message', '')
    if not user_message:
        return jsonify({'error': 'Message cannot be empty'}), 400

    if not chat_agent_instance:
        return jsonify({'error': 'Chat Agent is not initialized.'}), 500

    logging.info(f"Received chat message: {user_message}")
    full_response = ""
    try:
        session = chat_agent_instance.create_session()
        for chunk in session.ask(question=user_message, stream=True):
            if chunk and hasattr(chunk, 'content') and chunk.content is not None:
                # 只保留最后一个接收到的数据块，确保不重复
                full_response = chunk.content
        
        logging.info(f"Chat Agent response: {full_response}")
        # 在循环结束后返回完整的响应
        return jsonify({'response': full_response})
    
    except Exception as e:
        logging.error(f"Chat API failed: {e}")
        return jsonify({'error': 'An error occurred while communicating with the chat agent.'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True)
