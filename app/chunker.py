"""
分块模块：将文档页内容切分为适合检索的块
"""
from typing import List
from app.models import Chunk
from app.doc_parser import PageContent
import config
import re


class Chunker:
    """文档分块器"""
    
    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
        min_chunk_size: int = config.MIN_CHUNK_SIZE
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def chunk_document(
        self,
        pages: List[PageContent],
        doc_id: str,
        doc_name: str
    ) -> List[Chunk]:
        """
        将文档的页内容切分为块
        
        策略：
        1. 按段落边界优先切分
        2. 保留页码信息
        3. 块间有重叠，避免信息截断
        
        Args:
            pages: 文档各页内容
            doc_id: 文档 ID
            doc_name: 文档名称
            
        Returns:
            List[Chunk]: 切分后的块列表
        """
        chunks = []
        
        for page in pages:
            if not page.has_text or not page.text.strip():
                continue
            
            page_chunks = self._chunk_text(
                text=page.text,
                doc_id=doc_id,
                doc_name=doc_name,
                page_num=page.page_num
            )
            chunks.extend(page_chunks)
        
        return chunks
    
    def _chunk_text(
        self,
        text: str,
        doc_id: str,
        doc_name: str,
        page_num: int
    ) -> List[Chunk]:
        """
        切分单页文本
        
        Args:
            text: 页面文本
            doc_id: 文档 ID
            doc_name: 文档名称
            page_num: 页码
            
        Returns:
            List[Chunk]: 块列表
        """
        # 如果文本很短，直接作为一个块
        if len(text) <= self.chunk_size:
            if len(text) >= self.min_chunk_size:
                return [Chunk(
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page=page_num,
                    text=text.strip()
                )]
            return []
        
        # 按段落分割
        paragraphs = self._split_into_paragraphs(text)
        
        chunks = []
        current_text = ""
        
        for para in paragraphs:
            # 如果当前块加上这个段落会超长
            if len(current_text) + len(para) > self.chunk_size:
                # 保存当前块
                if len(current_text) >= self.min_chunk_size:
                    chunks.append(Chunk(
                        doc_id=doc_id,
                        doc_name=doc_name,
                        page=page_num,
                        text=current_text.strip()
                    ))
                
                # 开始新块，带重叠
                overlap_text = self._get_overlap(current_text)
                current_text = overlap_text + para + "\n"
            else:
                current_text += para + "\n"
        
        # 处理最后一块
        if len(current_text.strip()) >= self.min_chunk_size:
            chunks.append(Chunk(
                doc_id=doc_id,
                doc_name=doc_name,
                page=page_num,
                text=current_text.strip()
            ))
        
        return chunks
    
    def _split_into_paragraphs(self, text: str) -> List[str]:
        """
        将文本分割为段落
        
        尝试多种分割方式：
        1. 双换行（标准段落）
        2. 单换行 + 句号（中文习惯）
        3. 按句子分割（兜底）
        """
        # 先尝试双换行分割
        paragraphs = text.split("\n\n")
        
        # 如果段落太少或太长，改用单换行
        if len(paragraphs) <= 1 or max(len(p) for p in paragraphs) > self.chunk_size * 2:
            paragraphs = text.split("\n")
        
        # 过滤空段落
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        # 如果单个段落还是太长，按句子切
        result = []
        for para in paragraphs:
            if len(para) > self.chunk_size:
                sentences = self._split_into_sentences(para)
                result.extend(sentences)
            else:
                result.append(para)
        
        return result
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """按句子分割（中英文混合）"""
        # 中文句号、英文句号、问号、感叹号
        pattern = r'([。！？.!?])'
        parts = re.split(pattern, text)
        
        sentences = []
        current = ""
        
        for i, part in enumerate(parts):
            current += part
            # 如果是标点符号，这是一个句子的结尾
            if re.match(pattern, part):
                if current.strip():
                    sentences.append(current.strip())
                current = ""
        
        # 最后剩余的部分
        if current.strip():
            sentences.append(current.strip())
        
        return sentences
    
    def _get_overlap(self, text: str) -> str:
        """获取文本末尾的重叠部分"""
        if len(text) <= self.chunk_overlap:
            return text
        
        # 尝试在句子边界切割
        overlap_region = text[-self.chunk_overlap * 2:]
        
        # 找最后一个句子结束符
        for sep in ["。", ".", "！", "!", "？", "?"]:
            pos = overlap_region.rfind(sep)
            if pos > 0:
                return overlap_region[pos + 1:].strip() + " "
        
        # 找不到就直接切
        return text[-self.chunk_overlap:].strip() + " "


# 单例
chunker = Chunker()

