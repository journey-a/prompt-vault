"""提示词库验收脚本：对每条提示词填典型变量值，调真实 LLM，验证输出质量。

这不是单元测试（单元测试见 smoke_test.py），而是「验收测试」：
- 每条提示词用真实变量填一个典型输入
- 调火山方舟 deepseek-v4-1-flash 模型跑一遍
- 检查输出：非空、长度合理、未出现明显失败迹象（如「我不能」「抱歉」开头）
- 汇总成一张报告（控制台 + 可选 JSON）

用法：
    python scripts/eval_prompts.py
    python scripts/eval_prompts.py --out eval_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 加载 .env（复用现有配置），不要覆盖已存在的环境变量
_ENV = ROOT / ".env"
if _ENV.exists():
    for _line in _ENV.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _v = _line.split("=", 1)
        _k, _v = _k.strip(), _v.strip().strip('"').strip("'")
        os.environ.setdefault(_k, _v)

API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").strip()
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-1-flash-260910").strip()

SEED_PATH = ROOT / "data" / "seed_prompts.json"


# ---- 每条提示词的典型变量值（用真实、有代表性的输入，而不是占位符）----
SAMPLE_VALUES = {
    "代码内容": "def calc(a, b):\n    return a + b\n\nresult = calc('1', 2)  # 这里传了字符串",
    "岗位JD": "负责 AI Agent 应用的后端开发，要求熟悉 Python、FastAPI、LangChain，有 RAG 实践经验",
    "原始经历": "用 FastAPI 搭建了一个内部知识库问答服务，接入了向量检索和 LLM 生成",
    "公司名": "字节跳动",
    "岗位": "后端开发工程师",
    "主题": "如何设计一个高可用的向量检索服务",
    "工作记录": "完成了用户登录模块的重构；修复了 3 个线上 bug；跟进了支付接口联调；下周计划接入监控告警",
    "收件人身份": "直属领导",
    "语气": "正式且简洁",
    "邮件原文": "老板，那个需求我弄完了，你看看吧，有问题再说。",
    "文档内容": "这份报告介绍了公司第三季度的经营情况，营收同比增长 12%，但成本上升导致利润率下滑 3 个百分点，主要原因是原材料价格上涨和人力成本增加。",
    "关注点": "关键数据和风险点",
    "错误现象": "接口偶发超时，概率约 5%，高峰时段更明显",
    "期望行为": "接口在 200ms 内稳定返回",
    "相关代码": "async def query(q):\n    results = await db.execute(sql)\n    return results",
    "报错堆栈": "TimeoutError: connection timed out after 30s",
    "表结构": "orders(id, user_id, amount, status, created_at)",
    "查询需求": "统计最近一个月每天的下单金额总和",
    "歧义点": "金额字段是否含退款",
    "需求描述": "做一个支持多端同步的待办清单 App，用户可以创建、完成、删除任务，并支持分类和提醒",
    "目标用户": "个人用户和轻度团队",
    "使用场景": "给海外同事讲解架构设计",
    "英文原文": "我们把这个功能做了个灰度发布，先给 10% 的用户用。",
    "会议记录": "老张：上周的支付 bug 已经修复，测试通过；小李：新版本还没提测，卡在依赖库；王姐：客户反馈登录慢，需要排查。",
    "听众": "部门负责人",
    "时长": "15 分钟",
    "对方请求": "周末加班赶一个临时需求",
    "原因": "已经安排了家庭事务",
    "事项": "数据报表",
    "原定时间": "周三下班前",
    "对方身份": "合作方的项目经理",
    "概念": "大语言模型里的注意力机制",
    "我的背景": "刚入门 AI，只有一点 Python 基础",
    "原文": "你这个方案我觉得不行，问题很多。",
    "目标语气": "委婉、建设性",
    "目标读者": "平级同事",
    "目标语言": "英文",
    "章节内容": "这一章讲了 Transformer 的结构，包括编码器、解码器和自注意力机制。",
    "薪资区间": "25-30k",
    "我的底线": "25k",
    "我的优势": "两年 AI Agent 开发经验，主导过两个上线项目",
    "岗位": "AI Agent 后端",
    "时长": "1 分钟",
    "经历": "独立负责一个知识库问答项目，从需求到上线，最终把检索准确率从 60% 提升到 88%",
    "JD原文": "负责 LLM 应用开发，熟悉 Prompt 工程和 RAG，加分项：有 Agent 开发经验、熟悉 Python",
    "代码": "def process(data):\n    result = []\n    for item in data:\n        if item.status == 'active':\n            result.append(item)\n    return result",
    "疑问": "为什么这里用列表推导会更简洁",
    "需求": "设计一个用户登录接口",
    "约束": "需要支持手机号验证码和密码两种方式",
    "选项A": "自建知识库服务",
    "选项B": "用第三方 SaaS",
    "标准": "成本、可控性、上线速度",
    "目的地": "成都",
    "天数": "3 天",
    "预算": "3000 元",
    "偏好": "美食和人文，不赶景点",
    "商品": "一台二手 MacBook Air",
    "标价": "4500 元",
    "心理价": "3800 元",
    "食材": "鸡胸肉、青椒、洋葱",
    "口味": "微辣",
    "时间": "20 分钟",
    "决策": "要不要辞职去做自由职业",
    "方向列表": "继续上班 / 辞职创业 / 先兼职过渡",
    "顾虑": "收入不稳定、社保断缴",
}


def fill_template(content: str, variables: list[str]) -> tuple[str, list[str]]:
    """把 {{变量}} 替换成典型值。返回 (填充后的正文, 缺失的变量列表)。"""
    missing = []
    filled = content
    for v in variables:
        if v in SAMPLE_VALUES:
            filled = filled.replace("{{" + v + "}}", SAMPLE_VALUES[v])
        else:
            # 没配典型值的变量，用占位说明，但记录为缺失
            filled = filled.replace("{{" + v + "}}", f"[{v}]")
            missing.append(v)
    return filled, missing


def call_llm(client, content: str) -> tuple[bool, str]:
    """调用模型，返回 (是否成功, 输出文本或错误信息)。"""
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "你是专业的提示词助手，请严格按用户给出的指令执行任务。"},
                {"role": "user", "content": content},
            ],
            temperature=0.3,
            # 思考型模型会先产出 reasoning 再产出正文，max_tokens 要给足，
            # 否则思考吃满额度、正文为空（finish_reason=length）。
            # 实测复杂任务思考可达 1w+ token，故设 12000 保证正文完整输出。
            max_tokens=12000,
        )
        msg = resp.choices[0].message
        out = (msg.content or "").strip()
        # content 为空时，说明是思考型模型被截断或异常，返回失败原因而非静默吞掉
        if not out:
            reason = resp.choices[0].finish_reason
            return False, f"正文为空(finish_reason={reason})"
        return True, out
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


# 明显的「失败迹象」：模型拒绝、报错、空输出
FAIL_MARKERS = ["抱歉，我无法", "我不能", "作为一个 AI", "as an AI", "无法完成", "无法回答"]


def assess(out: str) -> tuple[bool, str]:
    """给输出打分：非空且长度合理、无失败迹象。返回 (通过, 备注)。"""
    if not out:
        return False, "空输出"
    if len(out) < 20:
        return False, f"输出过短({len(out)}字)"
    low = out.lower()
    for m in FAIL_MARKERS:
        if m.lower() in low:
            return False, f"疑似拒绝：{m}"
    return True, f"OK({len(out)}字)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="把结果写为 JSON 文件")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    ap.add_argument("--delay", type=float, default=0.3, help="每条之间的间隔秒数")
    ap.add_argument("--only", help="只跑指定 id（逗号分隔，用于重跑失败项）")
    args = ap.parse_args()

    if not API_KEY:
        print("[ERROR] 未配置 DEEPSEEK_API_KEY，无法做真实验收")
        return 2

    import openai
    client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL)

    prompts = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    if args.only:
        ids = {s.strip() for s in args.only.split(",") if s.strip()}
        prompts = [p for p in prompts if p["id"] in ids]
    if args.limit:
        prompts = prompts[: args.limit]

    print(f"共 {len(prompts)} 条提示词 · 模型 {MODEL} · base_url {BASE_URL}\n")
    print(f"{'结果':<6}{'分类':<10}{'提示词':<22}{'备注'}")
    print("-" * 90)

    results = []
    passed = 0
    for i, p in enumerate(prompts, 1):
        filled, missing = fill_template(p["content"], p.get("variables", []))
        ok, out = call_llm(client, filled)

        category = ""
        for t in p.get("tags", []):
            if t in ("办公沟通", "学习写作", "求职面试", "编程开发", "决策生活"):
                category = t
                break

        if ok:
            ok2, note = assess(out)
            verdict = "PASS" if ok2 else "FAIL"
            if ok2:
                passed += 1
            note = note + (f" · 缺变量样例[{','.join(missing)}]" if missing else "")
            # 预览输出前 40 字，方便人工扫一眼
            preview = out.replace("\n", " ")[:40]
            note = f"{note} | {preview}"
        else:
            verdict, note = "FAIL", out

        print(f"{verdict:<6}{category:<10}{p['name']:<22}{note}")
        results.append({
            "id": p["id"], "name": p["name"], "category": category,
            "verdict": verdict, "note": note,
            "missing_samples": missing,
            "output": out if ok else "",
        })
        if args.delay:
            time.sleep(args.delay)

    print("-" * 90)
    print(f"\n通过 {passed}/{len(prompts)} 条")

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已写入 {out_path}")

    return 0 if passed == len(prompts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
