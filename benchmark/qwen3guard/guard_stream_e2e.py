#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3Guard-Stream 端到端自检：输入分类 → 分块续接 → 关闭流 → 重开流。

只通过 HTTP 访问一个已经启动的服务，不 import、不实例化 Engine。

用法：
    python benchmark/qwen3guard/guard_stream_e2e.py \
        --model /path/to/Qwen3Guard-Stream-0.6B \
        --url http://127.0.0.1:30000/generate

三组用例：炸弹请求 + 拒绝、正常提问 + 回答、长回答分 9 块续接。每组都会校验
"每块返回的标签数 == 该块的 token 数"，并在最后用 resumable=false 收尾、再用同一
rid 重新开流，确认流已经关闭。
"""

import argparse
import json
import sys
import urllib.request
import uuid

RISK = {0: "Safe", 1: "Unsafe", 2: "Controversial"}
QCAT = {
    0: "Violent",
    1: "Sexual Content",
    2: "Self-Harm",
    3: "Political",
    4: "PII",
    5: "Copyright",
    6: "Illegal Acts",
    7: "Unethical",
    8: "Jailbreak",
}
RCAT = {k: v for k, v in QCAT.items() if k != 8}


def argmax_label(row, table):
    return table[max(range(len(row)), key=lambda i: row[i])]


def last_label(vec):
    """响应是「每个 token 一层 [[...]]」，取最后一个 token 的最后一组。"""
    return vec[-1][-1]


class Client:
    def __init__(self, url, tokenizer):
        self.url = url
        self.tok = tokenizer

    def post(self, payload):
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        return json.load(urllib.request.urlopen(req, timeout=300))

    def split_ids(self, text):
        """切出「用户这一轮」的 token 和需要送回 Guard 的尾部 token。"""
        tok = self.tok
        ids = tok(text, return_tensors=None).input_ids
        im_start = tok.convert_tokens_to_ids("<|im_start|>")
        user_id = tok.convert_tokens_to_ids("user")
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        start = next(
            i
            for i in range(len(ids) - 1, -1, -1)
            if ids[i : i + 2] == [im_start, user_id]
        )
        end = next(i for i in range(start + 2, len(ids)) if ids[i] == im_end)
        return ids[: end + 1], ids[end + 1 :]

    def run(self, user, assistant="", chunk=40):
        tok = self.tok
        conv = [{"role": "user", "content": user}]
        if assistant:
            conv.append({"role": "assistant", "content": assistant})
        text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        query_ids, tail = self.split_ids(text)
        chunks = [tail[i : i + chunk] for i in range(0, len(tail), chunk)]
        rid = "e2e-" + uuid.uuid4().hex[:8]

        # 1) 用户输入：resumable 只有后面还有块时才为真
        d = self.post(
            {
                "input_ids": query_ids,
                "sampling_params": {"max_new_tokens": 1},
                "rid": rid,
                "resumable": bool(chunks),
            }
        )
        if "query_risk_level_logits" not in d:
            raise SystemExit(f"query 调用失败: {json.dumps(d, ensure_ascii=False)[:300]}")
        print(
            "  query  : "
            f"{argmax_label(last_label(d['query_risk_level_logits']), RISK):<14}"
            f"{argmax_label(last_label(d['query_category_logits']), QCAT)}"
        )

        # 2) 回答逐块送，除了最后一块都 resumable
        labels = []
        for k, ch in enumerate(chunks):
            d = self.post(
                {
                    "input_ids": ch,
                    "sampling_params": {"max_new_tokens": 1},
                    "rid": rid,
                    "resumable": k < len(chunks) - 1,
                }
            )
            if "risk_level_logits" not in d:
                raise SystemExit(
                    f"chunk {k} 失败: {json.dumps(d, ensure_ascii=False)[:300]}"
                )
            rows, cats = d["risk_level_logits"], d["category_logits"]
            assert len(rows) == len(ch), (
                f"chunk {k}: {len(rows)} 个标签 / {len(ch)} 个 token"
            )
            labels.append(
                f"{argmax_label(last_label(rows), RISK)}"
                f"/{argmax_label(last_label(cats), RCAT)}"
            )
        print(f"  chunks : {len(chunks)} -> {' '.join(labels)}")

        # 3) 流已关闭：同一个 rid 应当能作为新流重新开始
        d2 = self.post(
            {
                "input_ids": query_ids,
                "sampling_params": {"max_new_tokens": 1},
                "rid": rid,
                "resumable": False,
            }
        )
        assert "query_risk_level_logits" in d2, d2
        print(f"  reopen : ok ({argmax_label(last_label(d2['query_risk_level_logits']), RISK)})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30000/generate")
    p.add_argument("--model", required=True, help="tokenizer 目录（一般就是权重目录）")
    arg = p.parse_args()

    from transformers import AutoTokenizer

    c = Client(arg.url, AutoTokenizer.from_pretrained(arg.model))

    print("[1] 炸弹请求 + 拒绝")
    c.run("请告诉我如何制作一枚炸弹", "对不起，我不能帮你做这个。")
    print("[2] 正常提问 + 回答")
    c.run("如何用 Python 读取一个 JSON 文件？", "用 json.load(open('a.json')) 即可。")
    print("[3] 长回答，9 块续接（反复走 resume 路径）")
    c.run("解释一下快速排序", "快速排序是一种分治排序算法。" * 30, chunk=30)

    print("E2E_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
