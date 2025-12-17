"""
数据模型定义
"""
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field
import uuid


def generate_id() -> str:
    """生成唯一 ID"""
    return str(uuid.uuid4())[:8]


# =============================================================================
# 文档相关
# =============================================================================
class Document(BaseModel):
    """文档元数据"""
    id: str = Field(default_factory=generate_id)
    filename: str
    upload_time: datetime = Field(default_factory=datetime.now)
    status: str = "processing"  # processing | ready | error
    page_count: int = 0
    chunk_count: int = 0
    error_msg: Optional[str] = None


class Chunk(BaseModel):
    """文档分块"""
    id: str = Field(default_factory=generate_id)
    doc_id: str
    doc_name: str
    page: int                    # 页码（1-based）
    text: str
    section: Optional[str] = None  # 章节标题（可选）


# =============================================================================
# 检索相关
# =============================================================================
class Evidence(BaseModel):
    """检索到的证据"""
    chunk_id: str
    doc_id: str
    doc_name: str
    page: int
    text: str
    score: float
    score_detail: Optional[dict] = None  # 调试用：{vec_score, bm25_score}


# =============================================================================
# 问答相关
# =============================================================================
class Citation(BaseModel):
    """引用"""
    doc_name: str
    page: int
    snippet: str  # 关键证据片段


class Answer(BaseModel):
    """回答结果"""
    conclusion: str                    # 简短结论（带内联引用）
    citations: List[Citation] = []     # 引用列表
    evidences: List[Evidence] = []     # 原始证据（可展开查看）


# =============================================================================
# API 请求/响应
# =============================================================================
class ChatRequest(BaseModel):
    """聊天请求"""
    question: str
    doc_ids: Optional[List[str]] = None  # 限定文档范围（可选）


class ChatResponse(BaseModel):
    """聊天响应"""
    answer: Answer
    retrieval_time_ms: float
    generation_time_ms: float


class DocumentResponse(BaseModel):
    """文档信息响应"""
    id: str
    filename: str
    upload_time: datetime
    status: str
    page_count: int
    chunk_count: int
    error_msg: Optional[str] = None


class UploadResponse(BaseModel):
    """上传响应"""
    doc_id: str
    filename: str
    message: str

