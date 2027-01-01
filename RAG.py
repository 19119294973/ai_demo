import hashlib
import math
import re

import chromadb

from open_ai import client
from pypdf import PdfReader

# 创建chroma数据库
chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

# 创建集合
collection = chroma_client.get_or_create_collection(
    name="knowledge_base",
    metadata={"nsew:space": "cosine"}
)

# 获取文本的hash
# hash的作用是找到新旧TXT文件中修改的部分
# 内容没有变化，hash值不会改变，内容变化，hash值也会变化
def get_text_hash(text: str):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

# 生成稳定的chunk ID
# ID由文件来源和hash值组成
def get_chunk_id(source: str, content_hash: str):
    raw = f"{source}:{content_hash}"
    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()

# 查询Chroma中已有的数据
def get_existing_chunks(source: str):
    results = collection.get(
        where={"source": source},
        include=["documents", "metadatas"]
    )

    existing_chunks = {}
    for doc_id, doc, metadata in zip(
        results["ids"],
        results["documents"],
        results["metadatas"]
    ):
        content_hash = metadata["content_hash"]
        existing_chunks[content_hash] = {
            "id": doc_id,
            "document": doc,
        }
    return existing_chunks

# 同步文件内容
def sync_documents(sentences: list[str], source: str):
    # 获取旧数据
    old_chunks = get_existing_chunks(source)
    # 准备新数据
    new_chunks = {}
    for text in sentences:
        # 计算文本hash值
        content_hash = get_text_hash(text)
        # 生成稳定id
        chunk_id = get_chunk_id(source, content_hash)
        new_chunks[content_hash] = {
            "id": chunk_id,
            "document": text,
        }
    # 找出新增数据
    # {"a", "b", "c"} - {"a", "b", "d"} = {"c"}
    added_hashes = new_chunks.keys() - old_chunks.keys()
    # 找出删除数据
    deleted_hashes = old_chunks.keys() - new_chunks.keys()
    # 保存新增数据
    if added_hashes:
        added_documents = [
            new_chunks[h]["document"] for h in added_hashes
        ]
        added_ids = [
            new_chunks[h]["id"] for h in added_hashes
        ]
        embeddings = get_embedding(added_documents)
        metadatas = [
            {
                "source": source,
                "content_hash": h,
            } for h in added_hashes
        ]
        collection.upsert(
            ids=added_ids,
            documents=added_documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
    # 删除旧数据
    if deleted_hashes:
        deleted_ids = [
            old_chunks[h]["id"] for h in deleted_hashes
        ]
        collection.delete(
            ids=deleted_ids,
        )

    return {
        "added": len(added_hashes),
        "deleted": len(deleted_hashes),
        "unchanged": len(new_chunks.keys() & old_chunks.keys())
    }

# 根据向量相似度检索
def search_documents(question: str, source: str = None, n_results: int = 3):
    question_embeddings = get_embedding([question])
    query_params = {
        "query_embeddings": question_embeddings,
        "n_results": n_results
    }
    if source:
        query_params["source"] = source
    # 根据向量相似度检索
    results = collection.query(**query_params)

    return results["documents"][0]

# 把文字转成向量
def get_embedding(texts: list):
    response = client.embeddings.create(
        model = "text-embedding-v4",
        input = texts,
        encoding_format = "float"
    )

    return [item.embedding for item in response.data]

# 读取txt文件
def load_txt(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    return text

# 读取PDF文件
# txt文件可以直接读取内容，但是PDF文件需要专门的解析库提取文字
# 如果 PDF 是扫描图片，没有可提取的文字，就需要额外使用 OCR 技术识别文字。
def load_pdf(file_path: str):
    reader = PdfReader(file_path)
    pages = []
    for page_number, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages.append({
                "page": page_number + 1,
                "text": text
            })
    return pages

# pages = load_pdf("./docutments/product.pdf")
# for page in pages:
#     print("页码：", page["page"])
#     print("内容：", page["text"])

# 1. 手动实现文字通过固定长度分块
def chunk_text(text: str, chunk_size: int = 20, overlap: int = 5):
    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size")
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        if start + chunk_size < length:
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - overlap
        else:
            chunks.append(text[start:length])
            start = length
    return chunks

# ts = chunk_text(t)
# vectors = get_embedding(ts)
# print("第一个向量内容：", vectors[0][:3])

'''
2. 手动实现文字通过语义分块
实现步骤如下：
2.1 把文本拆分成句子，通过Python正则表达式，把一段文本拆成多个句子
2.2 通过embedding把所有句子都转成向量，手动实现余弦相似度
2.3 根据相似度阀值自动生成chunk
'''
# 语义拆分文本
def split_sentences(text: str):
    pattern = re.compile(r"([。？！?!]+|(?<!\d)\.+(?!\d)+)")
    result = re.split(pattern, text)
    sentences = []
    for i in range(0, len(result) - 1, 2):
        sentence = (result[i] + result[i + 1]).strip()
        if sentence:
            sentences.append(sentence)
    if len(result) % 2 != 0:
        last_sentence = result[-1].strip()
        if last_sentence:
            sentences.append(last_sentence)
    return sentences
# 计算余弦相似度
def cosine_similarity(vector_a: list[float], vector_b: list[float]):
    if len(vector_a) != len(vector_b):
        raise ValueError("两个向量的维度必须一致")

    # 计算向量点积 vector_a[0] * vector_b[0] + vector_a[1] * vector_b[1]...
    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    # 计算向量模长 根号(vector_a[0]的平方+vector_a[1]的平方...) * 根号(vector_b[0]的平方+vector_b[1]的平方...)
    norm_a = math.sqrt(sum(a ** 2 for a in vector_a))
    norm_b = math.sqrt(sum(b ** 2 for b in vector_b))

    # 防止除以零
    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)
# 根据相似度阀值自动生成chunk
def semantic_chunking(sentences: list[str], embeddings: list[list[float]], threshold: float = 0.6):
    if len(sentences) != len(embeddings):
        raise ValueError("句子数量和向量数量不一致")
    if not sentences:
        return []
    text_chunks = []
    current_chunk = [sentences[0]]
    for i in range(len(sentences) - 1):
        similarity = cosine_similarity(embeddings[i], embeddings[i + 1])
        if similarity >= threshold:
            # 相似度足够高，加入当前chunk
            current_chunk.append(sentences[i + 1])
        else:
            # 相似度较低，保存当前chunk
            text_chunks.append("".join(current_chunk))
            # 创建新的chunk
            current_chunk = [sentences[i + 1]]
        # 保存最后一个chunk
    if current_chunk:
        text_chunks.append("".join(current_chunk))
    return text_chunks

source = "./docutments/product.txt"
text = load_txt(source)
sentences = split_sentences(text)
sync_documents(sentences, source)
#
# # 用户提出问题
# question = "手表的屏幕多大"
# results = search_documents(question)
# print(results)