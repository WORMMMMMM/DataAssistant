"""
索引模块：向量索引（FAISS）+ BM25 关键词索引
"""
import json
import pickle
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
import jieba

from app.models import Chunk, Document
import config


class EmbeddingModel:
    """本地 Embedding 模型封装"""
    
    _instance = None
    _model = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def _ensure_loaded(self):
        """延迟加载模型"""
        if self._model is None:
            print(f"[Indexer] 加载 Embedding 模型: {config.EMBEDDING_MODEL}")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(config.EMBEDDING_MODEL)
            print(f"[Indexer] 模型加载完成")
    
    def encode(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        """
        文本 → 向量
        
        Args:
            texts: 文本列表
            show_progress: 是否显示进度条
            
        Returns:
            np.ndarray: shape (n, dimension)
        """
        self._ensure_loaded()
        vectors = self._model.encode(
            texts,
            show_progress_bar=show_progress,
            normalize_embeddings=True  # 归一化，后续用内积就是余弦相似度
        )
        return vectors.astype(np.float32)


class Indexer:
    """
    双索引管理器：FAISS 向量索引 + BM25 关键词索引
    """
    
    def __init__(self, index_dir: Path = config.INDEX_DIR):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        self.embedding_model = EmbeddingModel()
        
        # 索引文件路径
        self.faiss_path = self.index_dir / "faiss.index"
        self.bm25_path = self.index_dir / "bm25.pkl"
        self.chunks_path = self.index_dir / "chunks.json"
        self.docs_path = self.index_dir / "documents.json"
        
        # 内存中的索引
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.bm25_index: Optional[BM25Okapi] = None
        self.chunks: List[Chunk] = []
        self.documents: List[Document] = []
        
        # 加载已有索引
        self._load()
    
    def _load(self):
        """从磁盘加载索引"""
        # 加载文档元数据
        if self.docs_path.exists():
            with open(self.docs_path, "r", encoding="utf-8") as f:
                docs_data = json.load(f)
                self.documents = [Document(**d) for d in docs_data]
        
        # 加载分块
        if self.chunks_path.exists():
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                chunks_data = json.load(f)
                self.chunks = [Chunk(**c) for c in chunks_data]
        
        # 加载 FAISS 索引
        if self.faiss_path.exists() and len(self.chunks) > 0:
            self.faiss_index = faiss.read_index(str(self.faiss_path))
        
        # 加载 BM25 索引
        if self.bm25_path.exists() and len(self.chunks) > 0:
            with open(self.bm25_path, "rb") as f:
                self.bm25_index = pickle.load(f)
        
        print(f"[Indexer] 已加载 {len(self.documents)} 份文档, {len(self.chunks)} 个分块")
    
    def _save(self):
        """保存索引到磁盘"""
        # 保存文档元数据
        with open(self.docs_path, "w", encoding="utf-8") as f:
            json.dump([d.model_dump(mode="json") for d in self.documents], f, ensure_ascii=False, indent=2)
        
        # 保存分块
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump([c.model_dump() for c in self.chunks], f, ensure_ascii=False, indent=2)
        
        # 保存 FAISS 索引
        if self.faiss_index is not None:
            faiss.write_index(self.faiss_index, str(self.faiss_path))
        
        # 保存 BM25 索引
        if self.bm25_index is not None:
            with open(self.bm25_path, "wb") as f:
                pickle.dump(self.bm25_index, f)
    
    def add_document(self, doc: Document, chunks: List[Chunk]) -> None:
        """
        添加文档到索引
        
        Args:
            doc: 文档元数据
            chunks: 文档的分块
        """
        if not chunks:
            print(f"[Indexer] 警告：文档 {doc.filename} 没有有效分块")
            doc.status = "error"
            doc.error_msg = "无法提取有效文本"
            # 更新已存在的文档
            self._update_or_add_document(doc)
            self._save()
            return
        
        print(f"[Indexer] 为文档 {doc.filename} 建立索引，共 {len(chunks)} 个分块")
        
        # 1. 生成向量
        texts = [c.text for c in chunks]
        vectors = self.embedding_model.encode(texts, show_progress=True)
        
        # 2. 更新 FAISS 索引
        if self.faiss_index is None:
            self.faiss_index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
        self.faiss_index.add(vectors)
        
        # 3. 更新 BM25 索引（需要重建整个索引）
        self.chunks.extend(chunks)
        tokenized_corpus = [self._tokenize(c.text) for c in self.chunks]
        self.bm25_index = BM25Okapi(tokenized_corpus)
        
        # 4. 更新文档状态
        doc.chunk_count = len(chunks)
        doc.status = "ready"
        self._update_or_add_document(doc)
        
        # 5. 保存
        self._save()
        print(f"[Indexer] 文档 {doc.filename} 索引完成")
    
    def _update_or_add_document(self, doc: Document):
        """更新已存在的文档，或添加新文档"""
        for i, d in enumerate(self.documents):
            if d.id == doc.id:
                self.documents[i] = doc
                return
        # 如果不存在，添加
        self.documents.append(doc)
    
    def remove_document(self, doc_id: str) -> bool:
        """
        删除文档及其索引
        
        注意：FAISS 不支持直接删除，需要重建索引
        
        Args:
            doc_id: 文档 ID
            
        Returns:
            是否成功
        """
        # 找到文档
        doc_idx = None
        for i, d in enumerate(self.documents):
            if d.id == doc_id:
                doc_idx = i
                break
        
        if doc_idx is None:
            return False
        
        # 删除文档
        del self.documents[doc_idx]
        
        # 删除相关分块
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        
        # 重建索引
        if self.chunks:
            texts = [c.text for c in self.chunks]
            vectors = self.embedding_model.encode(texts, show_progress=True)
            
            self.faiss_index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
            self.faiss_index.add(vectors)
            
            tokenized_corpus = [self._tokenize(c.text) for c in self.chunks]
            self.bm25_index = BM25Okapi(tokenized_corpus)
        else:
            self.faiss_index = None
            self.bm25_index = None
        
        self._save()
        return True
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """获取文档信息"""
        for d in self.documents:
            if d.id == doc_id:
                return d
        return None
    
    def get_all_documents(self) -> List[Document]:
        """获取所有文档"""
        return self.documents
    
    def search_vector(self, query: str, top_k: int = config.VECTOR_CANDIDATES) -> List[Tuple[int, float]]:
        """
        向量检索
        
        Args:
            query: 查询文本
            top_k: 返回数量
            
        Returns:
            List[(chunk_index, score)]
        """
        if self.faiss_index is None or self.faiss_index.ntotal == 0:
            return []
        
        query_vector = self.embedding_model.encode([query])
        
        k = min(top_k, self.faiss_index.ntotal)
        scores, indices = self.faiss_index.search(query_vector, k)
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:  # FAISS 返回 -1 表示无效
                results.append((int(idx), float(score)))
        
        return results
    
    def search_bm25(self, query: str, top_k: int = config.BM25_CANDIDATES) -> List[Tuple[int, float]]:
        """
        BM25 关键词检索
        
        Args:
            query: 查询文本
            top_k: 返回数量
            
        Returns:
            List[(chunk_index, score)]
        """
        if self.bm25_index is None:
            return []
        
        tokenized_query = self._tokenize(query)
        scores = self.bm25_index.get_scores(tokenized_query)
        
        # 获取 Top-K
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回有分数的
                results.append((int(idx), float(scores[idx])))
        
        return results
    
    def get_chunk(self, index: int) -> Optional[Chunk]:
        """根据索引获取分块"""
        if 0 <= index < len(self.chunks):
            return self.chunks[index]
        return None
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """根据 ID 获取分块"""
        for c in self.chunks:
            if c.id == chunk_id:
                return c
        return None
    
    def _tokenize(self, text: str) -> List[str]:
        """分词（中英文混合）"""
        # jieba 分词，过滤停用词和太短的词
        words = jieba.lcut(text)
        return [w.strip().lower() for w in words if len(w.strip()) > 1]
    
    @property
    def is_empty(self) -> bool:
        """索引是否为空"""
        return len(self.chunks) == 0


# 单例
indexer = Indexer()

