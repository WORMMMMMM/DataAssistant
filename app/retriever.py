"""
检索模块：混合检索（向量 + BM25）
"""
from typing import List, Optional, Dict
from app.models import Evidence, Chunk
from app.indexer import indexer
import config


class Retriever:
    """
    混合检索器
    
    流程：
    1. 向量检索召回 Top-N
    2. BM25 检索召回 Top-N
    3. 合并去重 + 融合打分
    4. 返回 Top-K 证据
    """
    
    def __init__(
        self,
        alpha: float = config.HYBRID_ALPHA,
        beta: float = config.HYBRID_BETA,
        vector_candidates: int = config.VECTOR_CANDIDATES,
        bm25_candidates: int = config.BM25_CANDIDATES,
        top_k: int = config.RETRIEVAL_TOP_K
    ):
        self.alpha = alpha  # 向量分数权重
        self.beta = beta    # BM25 分数权重
        self.vector_candidates = vector_candidates
        self.bm25_candidates = bm25_candidates
        self.top_k = top_k
    
    def search(
        self,
        query: str,
        doc_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None
    ) -> List[Evidence]:
        """
        混合检索
        
        Args:
            query: 用户查询
            doc_ids: 限定文档范围（可选）
            top_k: 返回数量（可选，默认用配置值）
            
        Returns:
            List[Evidence]: 排序后的证据列表
        """
        if indexer.is_empty:
            return []
        
        top_k = top_k or self.top_k
        
        # 1. 向量检索
        vec_results = indexer.search_vector(query, self.vector_candidates)
        
        # 2. BM25 检索
        bm25_results = indexer.search_bm25(query, self.bm25_candidates)
        
        # 3. 合并候选
        candidates: Dict[int, dict] = {}
        
        # 归一化向量分数
        vec_scores = [score for _, score in vec_results]
        vec_min, vec_max = (min(vec_scores), max(vec_scores)) if vec_scores else (0, 1)
        vec_range = vec_max - vec_min if vec_max > vec_min else 1
        
        for idx, score in vec_results:
            norm_score = (score - vec_min) / vec_range
            candidates[idx] = {
                "vec_score": score,
                "vec_score_norm": norm_score,
                "bm25_score": 0,
                "bm25_score_norm": 0
            }
        
        # 归一化 BM25 分数
        bm25_scores = [score for _, score in bm25_results]
        bm25_min, bm25_max = (min(bm25_scores), max(bm25_scores)) if bm25_scores else (0, 1)
        bm25_range = bm25_max - bm25_min if bm25_max > bm25_min else 1
        
        for idx, score in bm25_results:
            norm_score = (score - bm25_min) / bm25_range
            if idx in candidates:
                candidates[idx]["bm25_score"] = score
                candidates[idx]["bm25_score_norm"] = norm_score
            else:
                candidates[idx] = {
                    "vec_score": 0,
                    "vec_score_norm": 0,
                    "bm25_score": score,
                    "bm25_score_norm": norm_score
                }
        
        # 4. 计算融合分数
        for idx, scores in candidates.items():
            scores["final_score"] = (
                self.alpha * scores["vec_score_norm"] +
                self.beta * scores["bm25_score_norm"]
            )
        
        # 5. 过滤文档范围
        if doc_ids:
            filtered = {}
            for idx, scores in candidates.items():
                chunk = indexer.get_chunk(idx)
                if chunk and chunk.doc_id in doc_ids:
                    filtered[idx] = scores
            candidates = filtered
        
        # 6. 排序取 Top-K
        sorted_candidates = sorted(
            candidates.items(),
            key=lambda x: x[1]["final_score"],
            reverse=True
        )[:top_k]
        
        # 7. 构造证据
        evidences = []
        for idx, scores in sorted_candidates:
            chunk = indexer.get_chunk(idx)
            if chunk:
                evidences.append(Evidence(
                    chunk_id=chunk.id,
                    doc_id=chunk.doc_id,
                    doc_name=chunk.doc_name,
                    page=chunk.page,
                    text=chunk.text,
                    score=scores["final_score"],
                    score_detail={
                        "vec_score": scores["vec_score"],
                        "bm25_score": scores["bm25_score"]
                    }
                ))
        
        return evidences
    
    def search_by_doc(
        self,
        query: str,
        doc_id: str,
        top_k: Optional[int] = None
    ) -> List[Evidence]:
        """在指定文档中检索"""
        return self.search(query, doc_ids=[doc_id], top_k=top_k)


# 单例
retriever = Retriever()

