"""
文档解析模块：PDF / DOCX → 结构化文本
"""
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from pathlib import Path
from typing import List, Tuple
from dataclasses import dataclass


@dataclass
class PageContent:
    """单页内容"""
    page_num: int      # 1-based 页码
    text: str
    has_text: bool     # 是否有可提取的文本（否则可能是扫描件）


class DocumentParser:
    """文档解析器"""
    
    def parse(self, file_path: Path) -> List[PageContent]:
        """
        解析文档，返回按页组织的内容
        
        Args:
            file_path: 文档路径
            
        Returns:
            List[PageContent]: 每页的内容
        """
        suffix = file_path.suffix.lower()
        
        if suffix == ".pdf":
            return self._parse_pdf(file_path)
        elif suffix in [".docx", ".doc"]:
            return self._parse_docx(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")
    
    def _parse_pdf(self, file_path: Path) -> List[PageContent]:
        """解析 PDF"""
        pages = []
        
        with fitz.open(file_path) as doc:
            for page_num, page in enumerate(doc, start=1):
                # 提取文本
                text = page.get_text("text")
                text = self._clean_text(text)
                
                # 判断是否有有效文本
                has_text = len(text.strip()) > 20  # 太短视为无文本
                
                pages.append(PageContent(
                    page_num=page_num,
                    text=text,
                    has_text=has_text
                ))
        
        return pages
    
    def _parse_docx(self, file_path: Path) -> List[PageContent]:
        """
        解析 DOCX
        
        注意：DOCX 没有明确的"页"概念，这里把整个文档当作一页处理，
        或者按段落数估算分页（每 ~30 段一页）
        """
        doc = DocxDocument(file_path)
        
        # 收集所有段落文本
        paragraphs = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                paragraphs.append(text)
        
        # 也处理表格中的文本
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text = cell.text.strip()
                    if text:
                        paragraphs.append(text)
        
        full_text = "\n\n".join(paragraphs)
        full_text = self._clean_text(full_text)
        
        # 简单估算分页（每 3000 字一页）
        chars_per_page = 3000
        pages = []
        
        if len(full_text) <= chars_per_page:
            pages.append(PageContent(
                page_num=1,
                text=full_text,
                has_text=len(full_text.strip()) > 20
            ))
        else:
            # 按字数切分，尽量在段落边界切
            current_page = 1
            current_text = ""
            
            for para in full_text.split("\n\n"):
                if len(current_text) + len(para) > chars_per_page and current_text:
                    pages.append(PageContent(
                        page_num=current_page,
                        text=current_text.strip(),
                        has_text=True
                    ))
                    current_page += 1
                    current_text = para + "\n\n"
                else:
                    current_text += para + "\n\n"
            
            # 最后一页
            if current_text.strip():
                pages.append(PageContent(
                    page_num=current_page,
                    text=current_text.strip(),
                    has_text=True
                ))
        
        return pages
    
    def _clean_text(self, text: str) -> str:
        """清理文本"""
        # 合并多个空白
        import re
        text = re.sub(r'[ \t]+', ' ', text)
        # 合并多个换行
        text = re.sub(r'\n{3,}', '\n\n', text)
        # 去除首尾空白
        text = text.strip()
        return text
    
    def get_page_count(self, file_path: Path) -> int:
        """获取页数"""
        suffix = file_path.suffix.lower()
        
        if suffix == ".pdf":
            with fitz.open(file_path) as doc:
                return len(doc)
        elif suffix in [".docx", ".doc"]:
            # DOCX 估算
            pages = self._parse_docx(file_path)
            return len(pages)
        else:
            return 0


# 单例
parser = DocumentParser()

