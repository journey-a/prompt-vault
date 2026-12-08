"""智能增强层：自动打标签、抽取变量、给优化建议。

有 DEEPSEEK_API_KEY 时走 DeepSeek；没有就用本地规则引擎。
降级不是"功能砍掉"，而是换成确定性、可解释、零成本的实现——
这对离线演示和面试讲架构都更友好。
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

# 只认两种明确的占位符语法；尖括号 <x> 会误报 HTML 标签和普通引用，故不采用
VAR_PATTERNS = [
    re.compile(r"\{\{\s*([^{}]{1,40}?)\s*\}\}"),
    re.compile(r"【([^】\n]{1,30})】"),
]

TAG_RULES = [
    (("简历", "面试", "求职", "岗位", "JD", "offer"), "求职"),
    (("代码", "编程", "bug", "重构", "函数", "python", "sql", "调试"), "编程"),
    (("周报", "日报", "汇报", "总结", "会议纪要", "OKR"), "办公"),
    (("邮件", "沟通", "回复", "措辞", "话术"), "沟通"),
    (("翻译", "英文", "english", "润色", "改写"), "语言"),
    (("论文", "文献", "摘要", "研报", "阅读"), "阅读"),
    (("产品", "需求", "PRD", "方案", "用户故事"), "产品"),
    (("数据", "分析", "图表", "报表", "统计"), "数据"),
]

SYSTEM_PROMPT = """你是一个提示词工程专家。用户会给你一条提示词的草稿，请输出 JSON（不要 markdown 代码块），包含以下字段：
- tags: 字符串数组，2-4 个中文标签，从场景和任务类型归纳
- variables: 字符串数组，这条提示词里应该被替换的变量名（用简洁中文，如"目标岗位"）
- scenario: 一句话说明什么时候该用这条提示词
- tip: 一条具体的改进建议，指出当前提示词最缺什么
- optimized: 按建议改写后的完整提示词正文，保留原意，结构清晰

只输出 JSON，不要解释。"""


class Intelligence:
    """智能增强层。

    为什么用 openai SDK 而不是 httpx 裸 POST：
    - DeepSeek 完全兼容 OpenAI 协议，SDK 只是换 base_url，代码不变；
    - SDK 自带指数退避重试（覆盖 429/5xx/连接错误），一次网络抖动不会
      让整个请求直接降级——这是裸 POST 最容易漏掉的一环；
    - 底层复用连接池，省掉每次调用的 TCP/TLS 握手；
    - 异常有类型，能区分"该重试"（限流、超时、5xx）和"重试也没用"
      （参数错、鉴权失败），从而决定降级还是明确报错。

    base_url 抽象让多 provider 切换成本极低：DeepSeek / OpenAI /
    本地 Ollama 只改一个环境变量。
    """

    def __init__(self):
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        # SDK 要的是 base_url（不带 /v1/chat/completions）
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        self._client: OpenAI | None = None
        if self.api_key:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                max_retries=3,      # 指数退避，覆盖 408/429/5xx 与连接错误
                timeout=30.0,
            )

    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def mode(self) -> str:
        return "deepseek" if self.available else "rules"

    def _call(self, user_text: str) -> Dict:
        """调 DeepSeek 并解析成结构化结果。

        异常不在这里吞掉，交由 suggest() 按类型分级处理——
        这一层只负责"发请求"和"解析返回"。
        """
        assert self._client is not None
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        content = (resp.choices[0].message.content or "").strip()
        # json_object 模式下通常不带围栏，但模型偶尔仍会带，保底清一次
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
        data = json.loads(content)
        return {
            "tags": self._str_list(data.get("tags")),
            "variables": self._str_list(data.get("variables")),
            "scenario": str(data.get("scenario", ""))[:300],
            "tip": str(data.get("tip", ""))[:500],
            "optimized": str(data.get("optimized", ""))[:8000],
        }

    @staticmethod
    def _str_list(value) -> List[str]:
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()][:8]
        return []

    def _rules(self, payload: Dict) -> Dict:
        content = payload.get("content", "")
        name = payload.get("name", "")
        haystack = f"{name} {content} {payload.get('scenario', '')}".lower()

        variables = []
        for pattern in VAR_PATTERNS:
            variables.extend(pattern.findall(content))
        variables = list(dict.fromkeys(v.strip() for v in variables if v.strip()))[:8]

        tags = []
        for keywords, tag in TAG_RULES:
            if any(k.lower() in haystack for k in keywords):
                tags.append(tag)
        tags = (tags or ["通用"])[:4]

        scenario = payload.get("scenario", "")
        if not scenario:
            scenario = f"需要{name}时调用"

        missing = []
        if not re.search(r"\{\{|【[^】]+】", content):
            missing.append("把可替换部分写成 {{变量}} 占位符")
        if not re.search(r"步骤|要求|输出格式|以此为|请", content):
            missing.append("补上明确的输出格式或步骤约束")
        if len(content) < 60:
            missing.append("增加 1-2 个输入输出示例（few-shot）")
        tip = "；".join(missing) or "结构完整，可补充一句角色设定来稳定风格"

        optimized = f"你是一位资深专家，请完成以下任务。\n\n任务：{content}\n\n要求：\n1. 分步骤给出结果\n2. 结论前置，关键处加粗\n3. 如有不确定之处，明确标注"

        return {
            "tags": tags,
            "variables": variables,
            "scenario": scenario[:300],
            "tip": tip,
            "optimized": optimized,
        }

    def suggest(self, payload: Dict) -> Dict:
        """payload: {name, content, scenario?, tags?, variables?}

        异常分三级，避免"所有失败都等于降级"：
        - 可恢复（限流 / 超时 / 5xx / 连接断开）：SDK 已重试仍失败，
          降级到规则引擎，并在 source 里说明原因；
        - 配置错误（参数不合法 / 模型名不存在 / 鉴权失败）：重试无意义，
          降级的同时把问题显式标出来，不能让它伪装成"正常规则输出"；
        - 解析失败（模型返回了非 JSON）：降级，这类问题是模型偶发的。
        """
        if not self.available:
            result = self._rules(payload)
            result["source"] = "rules"
            return result

        user_text = (
            f"名称：{payload.get('name', '')}\n"
            f"场景：{payload.get('scenario', '')}\n"
            f"正文：{payload.get('content', '')}\n"
            f"现有标签：{payload.get('tags', [])}\n"
            f"现有变量：{payload.get('variables', [])}"
        )
        try:
            result = self._call(user_text)
            result["source"] = "deepseek"
            return result
        # 注意顺序：子类必须排在父类前面。RateLimitError / BadRequestError
        # 都是 APIStatusError 的子类，先匹配到具体类型才有意义。
        except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
            # 已由 SDK 重试过，仍失败说明上游确实不可用
            reason = f"限流/超时/连接失败：{str(exc)[:100]}"
        except BadRequestError as exc:
            # 400 通常是请求构造问题（如模型不支持 json_object），重试无用
            reason = f"请求参数被拒：{str(exc)[:100]}"
        except APIStatusError as exc:
            # 401/404/5xx 等：鉴权、模型名或服务端问题
            reason = f"服务端错误 {exc.status_code}：{str(exc)[:100]}"
        except json.JSONDecodeError as exc:
            reason = f"返回不是合法 JSON：{str(exc)[:100]}"
        except Exception as exc:
            reason = f"未预期错误 {type(exc).__name__}：{str(exc)[:100]}"

        result = self._rules(payload)
        result["source"] = f"rules (DeepSeek {reason})"
        return result

    def describe(self) -> dict:
        return {
            "mode": self.mode,
            "model": self.model if self.available else None,
            "base_url": self.base_url if self.available else None,
            "client": "openai-sdk" if self.available else None,
            "hint": (
                "已接入 DeepSeek（openai SDK，含自动重试）"
                if self.available
                else "未配置 DEEPSEEK_API_KEY，使用本地规则引擎"
            ),
        }
