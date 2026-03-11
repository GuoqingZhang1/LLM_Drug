import os
import requests
import zipfile
from tqdm import tqdm  # 可选：显示进度条

def download_and_extract(url, target_dir):
    """
    从给定URL下载ZIP文件到临时位置，然后解压到目标目录。
    :param url: ZIP文件的下载链接
    :param target_dir: 最终解压的目标文件夹路径
    """
    # 确保目标目录存在
    os.makedirs(target_dir, exist_ok=True)
    temp_zip_path = os.path.join(target_dir, "temp.zip")
    
    # 下载文件（带进度条）
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(temp_zip_path, 'wb') as f, tqdm(
        desc="Downloading",
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=1024):
            f.write(chunk)
            bar.update(len(chunk))
    
    # 解压ZIP到目标目录
    with zipfile.ZipFile(temp_zip_path, 'r') as zip_ref:
        zip_ref.extractall(target_dir)
    
    # 删除临时ZIP文件（可选）
    os.remove(temp_zip_path)
    print(f"&#9989; 文件已解压至 {target_dir}")

if __name__ == "__main__":
    # 示例用法
    file_url = "https://www.bindingdb.org/rwd/bind/downloads/BindingDB_All_202507_tsv.zip"  # 替换为实际URL
    output_folder = "/public/home/ruanhj/.data/"     # 集群上的存储路径
    download_and_extract(file_url, output_folder)
