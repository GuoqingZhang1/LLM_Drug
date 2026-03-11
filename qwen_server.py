import json
import os
import arxiv
import fitz  # PyMuPDF
import requests
import shutil

from fastapi import FastAPI, Query
from fastapi.responses import PlainTextResponse
from qwen_agent.llm import get_chat_model

app = FastAPI()

def download_and_summarize_arxiv(arxiv_id: str):
    try:
        # 查找并下载 arXiv 论文 PDF
        search = arxiv.Search(id_list=[arxiv_id])
        paper = next(search.results())
        pdf_url = paper.pdf_url

        print(f'Downloading PDF from: {pdf_url}')
        response = requests.get(pdf_url)
        if response.status_code != 200:
            return json.dumps({'error': 'Failed to download PDF.'})

        # 创建临时目录并保存 PDF 文件
        temp_dir = 'temp'
        os.makedirs(temp_dir, exist_ok=True)
        pdf_path = os.path.join(temp_dir, f"{arxiv_id}.pdf")
        with open(pdf_path, 'wb') as f:
            f.write(response.content)

        # 提取文本内容
        doc = fitz.open(pdf_path)
        full_text = ''.join([page.get_text() for page in doc])
        doc.close()

        # 截断前 100000 字符（防止文本太长）
        Maxlen = 100000
        summary_input = full_text[:Maxlen] if len(full_text) > Maxlen else full_text

        return json.dumps({'arxiv_id': arxiv_id, 'content': summary_input})

    except Exception as e:
        return json.dumps({'error': str(e)})

    finally:
        if os.path.exists('temp'):
            shutil.rmtree('temp')


@app.get("/chat")
def chat(query: str = Query(..., description="User request, e.g. 'Summarize arXiv xxxx.xxxxx' or 'What is the conclusion of xxxx.xxxxx'?")):
    llm = get_chat_model({
        'model': '/public/home/lijinyang/modelbase/Qwen3-32B',
        'model_server': 'http://10.128.3.38:8898/v1',
        'api_key': 'EMPTY',
        'generate_cfg': {
            'fncall_prompt_type': 'qwen'
        },
    })

    messages = [
        {
            'role': 'system',
            'content': (
                "You are an assistant that can read and analyze arXiv papers. "
                "You help users summarize content, answer questions, explain methods, or extract insights. "
                "Use the available tools to download papers if needed."
                "/no_think"
            )
        },
        {'role': 'user', 'content': query}
    ]

    functions = [{
        'name': 'download_and_summarize_arxiv',
        'description': 'Download a paper from arXiv and return its full content so the assistant can help with tasks such as summarizing, answering questions, or extracting insights.',
        'parameters': {
            'type': 'object',
            'properties': {
                'arxiv_id': {
                    'type': 'string',
                    'description': 'The arXiv paper ID, e.g., 2405.12345',
                },
            },
            'required': ['arxiv_id'],
        },
    }]

    print('# Assistant Response 1:')
    responses = llm.chat(messages=messages, functions=functions, stream=False)
    print(responses)

    messages.extend(responses)
    last_response = messages[-1]

    if last_response.get('function_call'):
        function_name = last_response['function_call']['name']
        function_args = json.loads(last_response['function_call']['arguments'])

        # 调用函数，获取论文内容
        function_response = download_and_summarize_arxiv(arxiv_id=function_args.get('arxiv_id'))

        # 加入 function 响应
        messages.append({
            'role': 'function',
            'name': function_name,
            'content': function_response,
        })

        print('# Assistant Response 2 (Final):')
        final_response = llm.chat(messages=messages, functions=functions, stream=False)

        # fallback：如果 LLM 没有明确回应
        if not final_response[-1]['content'].strip():
            return PlainTextResponse(f"The paper {function_args.get('arxiv_id')} has been processed. You can now ask me to summarize, explain, or answer questions about it.")

        return PlainTextResponse(final_response[-1]['content'])

    return PlainTextResponse(last_response['content'])
