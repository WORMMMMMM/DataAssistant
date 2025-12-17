"""
问答模块：基于证据生成带引用的回答
"""
from typing import List, Optional
from app.models import Evidence, Answer, Citation
from app.llm_client import get_llm_client
from app.retriever import retriever
import time


# 系统提示词（强制基于证据回答）
SYSTEM_PROMPT = """你是一个"文档问答助手"。你只能基于下方提供的【证据】回答用户问题。

## 严格规则
1. 你的回答必须**完全基于证据**，禁止编造任何未在证据中出现的信息。
2. 每个结论都要**标注引用**，格式：[文档名, 第X页]
3. 如果证据不足以回答，直接说"资料中未找到相关内容"，不要猜测。
4. 回答要**简短精准**，不要长篇大论。
5. 如果多条证据有相关信息，综合后给出结论，并列出所有相关引用。

## 输出格式
先给出简短结论（带引用），然后可以补充关键细节。
示例：
"AGX Orin 的内存带宽为 204.8 GB/s [AGX_Datasheet.pdf, 第3页]。它采用 LPDDR5 内存技术 [AGX_Datasheet.pdf, 第3页]。"
"""


def format_evidences(evidences: List[Evidence]) -> str:
    """格式化证据供 LLM 使用"""
    if not evidences:
        return "【无可用证据】"
    
    parts = []
    for i, ev in enumerate(evidences, 1):
        parts.append(f"【证据{i}】\n文档：{ev.doc_name}\n页码：第{ev.page}页\n内容：{ev.text}\n")
    
    return "\n".join(parts)


def build_user_prompt(question: str, evidences: List[Evidence]) -> str:
    """构建用户提示"""
    evidence_text = format_evidences(evidences)
    
    return f"""## 证据（共 {len(evidences)} 条）
{evidence_text}

## 用户问题
{question}

## 请基于上述证据回答（简短结论 + 引用）"""


class Answerer:
    """问答器"""
    
    def answer(
        self,
        question: str,
        doc_ids: Optional[List[str]] = None,
        top_k: int = 5
    ) -> tuple[Answer, float, float]:
        """
        回答用户问题
        
        Args:
            question: 用户问题
            doc_ids: 限定文档范围（可选）
            top_k: 检索的证据数量
            
        Returns:
            (Answer, retrieval_time_ms, generation_time_ms)
        """
        # 1. 检索证据
        t0 = time.time()
        evidences = retriever.search(question, doc_ids=doc_ids, top_k=top_k)
        retrieval_time = (time.time() - t0) * 1000
        
        # 2. 如果没有证据
        if not evidences:
            return Answer(
                conclusion="抱歉，当前没有已索引的文档，或者未找到相关内容。请先上传文档。",
                citations=[],
                evidences=[]
            ), retrieval_time, 0
        
        # 3. 调用 LLM 生成回答
        t1 = time.time()
        
        llm = get_llm_client()
        user_prompt = build_user_prompt(question, evidences)
        
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
        
        conclusion = llm.chat(messages)
        generation_time = (time.time() - t1) * 1000
        
        # 4. 提取引用（简化处理：从回答中提取，或直接用证据构造）
        citations = self._extract_citations(conclusion, evidences)
        
        return Answer(
            conclusion=conclusion,
            citations=citations,
            evidences=evidences
        ), retrieval_time, generation_time
    
    def _extract_citations(
        self,
        conclusion: str,
        evidences: List[Evidence]
    ) -> List[Citation]:
        """
        从回答中提取引用
        
        简化实现：直接用证据构造引用列表
        """
        citations = []
        seen = set()
        
        for ev in evidences:
            key = (ev.doc_name, ev.page)
            if key not in seen:
                seen.add(key)
                # 取证据的前 100 字作为摘要
                snippet = ev.text[:100] + "..." if len(ev.text) > 100 else ev.text
                citations.append(Citation(
                    doc_name=ev.doc_name,
                    page=ev.page,
                    snippet=snippet
                ))
        
        return citations


# 单例
answerer = Answerer()

