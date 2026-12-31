import os
import json
import sys
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Mapping
from queue import Queue
from threading import Lock
import requests
import dotenv
import argparse
from tqdm import tqdm

import langchain_core.exceptions
from pydantic import ValidationError
from langchain_openai import ChatOpenAI
from langchain.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from structure import Structure
from content_filter import is_sensitive
from runtime import (
    build_chat_openai_kwargs,
    extract_partial_ai_fields,
    normalize_llm_topics,
    raise_if_processing_failed,
)

TRANSIENT_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
TRANSIENT_ERROR_MARKERS = (
    "timeout",
    "timed out",
    "temporarily unavailable",
    "connection reset",
    "connection aborted",
    "rate limit",
    "too many requests",
)

if os.path.exists('.env'):
    dotenv.load_dotenv()
with open("template.txt", encoding="utf-8") as f:
    template = f.read()
with open("system.txt", encoding="utf-8") as f:
    system = f.read()

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="jsonline data file")
    parser.add_argument("--max_workers", type=int, default=1, help="Maximum number of parallel workers")
    parser.add_argument("--test-one", action="store_true",
                        help="Validate one paper without retries or writing a daily report")
    parser.add_argument("--paper-id", type=str,
                        help="Paper ID to use with --test-one")
    parser.add_argument("--test-count", type=int,
                        help="Validate the first N papers without writing a daily report")
    return parser.parse_args()


def _error_status_code(error: Exception) -> int | None:
    """Extract an HTTP status from common OpenAI/httpx exception shapes."""
    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    return status_code if isinstance(status_code, int) else None


def _is_transient_error(error: Exception) -> bool:
    status_code = _error_status_code(error)
    if status_code in TRANSIENT_STATUS_CODES:
        return True
    message = str(error).lower()
    return any(marker in message for marker in TRANSIENT_ERROR_MARKERS)


def _invoke_with_retry(chain, payload: Dict, *, test_one: bool, paper_id: str):
    """Retry network/provider failures without hiding auth or schema errors."""
    attempts = 1 if test_one else 3
    for attempt in range(attempts):
        try:
            return chain.invoke(payload)
        except Exception as error:
            if attempt + 1 >= attempts or not _is_transient_error(error):
                raise
            delay = min(30, 2**attempt)
            print(
                f"Transient AI error for {paper_id} "
                f"(attempt {attempt + 1}/{attempts}); retrying in {delay}s: {error}",
                file=sys.stderr,
            )
            time.sleep(delay)

def process_single_item(chain, item: Dict, language: str, *, test_one=False) -> Dict:
    def check_github_code(content: str) -> Dict:
        """提取并验证 GitHub 链接"""
        code_info = {}

        # 1. 优先匹配 github.com/owner/repo 格式
        github_pattern = r"https?://github\.com/([a-zA-Z0-9-_]+)/([a-zA-Z0-9-_\.]+)"
        match = re.search(github_pattern, content)
        
        if match:
            owner, repo = match.groups()
            # 清理 repo 名称，去掉可能的 .git 后缀或末尾的标点
            repo = re.sub(r"\.git$", "", repo).rstrip(".,)")
            
            full_url = f"https://github.com/{owner}/{repo}"
            code_info["code_url"] = full_url
            
            # 尝试调用 GitHub API 获取信息
            github_token = os.environ.get("TOKEN_GITHUB")
            headers = {"Accept": "application/vnd.github.v3+json"}
            if github_token:
                headers["Authorization"] = f"token {github_token}"
            
            try:
                api_url = f"https://api.github.com/repos/{owner}/{repo}"
                resp = requests.get(api_url, headers=headers, timeout=5)
                if resp.status_code == 200:
                    data = resp.json()
                    code_info["code_stars"] = data.get("stargazers_count", 0)
                    code_info["code_last_update"] = data.get("pushed_at", "")[:10]
            except Exception:
                # API 调用失败不影响主流程
                pass
            return code_info

        # 2. 如果没有 github.com，尝试匹配 github.io
        github_io_pattern = r"https?://[a-zA-Z0-9-_]+\.github\.io(?:/[a-zA-Z0-9-_\.]+)*"
        match_io = re.search(github_io_pattern, content)
        
        if match_io:
            url = match_io.group(0)
            # 清理末尾标点
            url = url.rstrip(".,)")
            code_info["code_url"] = url
            # github.io 不进行 star 和 update 判断
                
        return code_info

    # 检查 summary 字段
    if is_sensitive(item.get("summary", "")):
        return None

    # 检测代码可用性
    code_info = check_github_code(item.get("summary", ""))
    if code_info:
        item.update(code_info)

    """处理单个数据项"""
    # Default structure with meaningful fallback values
    default_ai_fields = {
        "tldr": "Summary generation failed",
        "motivation": "Motivation analysis unavailable",
        "method": "Method extraction failed",
        "result": "Result analysis unavailable",
        "conclusion": "Conclusion extraction failed"
    }
    
    paper_title = (item.get("title") or "").strip()
    paper_summary = (item.get("summary") or "").strip()
    content_payload = f"标题：{paper_title}\n\n摘要：{paper_summary}" if paper_title else paper_summary

    max_parse_attempts = 1 if test_one else 2
    for attempt in range(max_parse_attempts):
        try:
            response: Structure = _invoke_with_retry(
                chain,
                {
                    "language": language,
                    "content": content_payload,
                },
                test_one=test_one,
                paper_id=item.get("id", "unknown"),
            )
            if test_one and (not isinstance(response, Structure) or
                             any(not getattr(response, k).strip() for k in default_ai_fields)):
                raise ValueError("Expected a complete structured paper analysis")
            if response is None:
                if attempt + 1 < max_parse_attempts:
                    print(
                        f"Empty structured response for {item.get('id', 'unknown')}, retrying...",
                        file=sys.stderr,
                    )
                    continue
                item['AI'] = dict(default_ai_fields)
                print(
                    f"Using default AI data for {item.get('id', 'unknown')} after empty response",
                    file=sys.stderr,
                )
            else:
                item['AI'] = response.model_dump()
            break
        except ValidationError as e:
            if test_one:
                raise
            if attempt + 1 < max_parse_attempts:
                print(
                    f"Validation error for {item.get('id', 'unknown')}, retrying: {e}",
                    file=sys.stderr,
                )
                continue
            partial_data = extract_partial_ai_fields(
                e.errors(), tuple(default_ai_fields.keys())
            )
            item['AI'] = {**default_ai_fields, **partial_data}
            print(
                f"Using partial AI data after validation error for {item.get('id', 'unknown')}: {list(partial_data.keys())}",
                file=sys.stderr,
            )
            break
        except langchain_core.exceptions.OutputParserException as e:
            if test_one:
                raise
            # 尝试从错误信息中提取 JSON 字符串并修复
            error_msg = str(e)
            partial_data = {}
            
            if "Function Structure arguments:" in error_msg:
                try:
                    # 提取 JSON 字符串
                    json_str = error_msg.split("Function Structure arguments:", 1)[1].strip().split('are not valid JSON')[0].strip()
                    # 预处理 LaTeX 数学符号 - 使用四个反斜杠来确保正确转义
                    json_str = json_str.replace('\\', '\\\\')
                    # 尝试解析修复后的 JSON
                    partial_data = json.loads(json_str)
                except Exception as json_e:
                    print(f"Failed to parse JSON for {item.get('id', 'unknown')}: {json_e}", file=sys.stderr)
            
            # Merge partial data with defaults to ensure all fields exist
            item['AI'] = {**default_ai_fields, **partial_data}
            print(f"Using partial AI data for {item.get('id', 'unknown')}: {list(partial_data.keys())}", file=sys.stderr)
            break
        except Exception as e:
            paper_id = item.get("id", "unknown")
            print(
                f"Unexpected error for {paper_id}: {type(e).__name__}: {e}",
                file=sys.stderr,
            )
            raise RuntimeError(
                f"AI request failed for {paper_id}: {type(e).__name__}: {e}"
            ) from e
    
    # Final validation to ensure all required text fields exist and topics is a clean canonical list
    for field in default_ai_fields.keys():
        if field not in item['AI'] or not item['AI'][field]:
            item['AI'][field] = default_ai_fields[field]
    item['AI']['topics'] = normalize_llm_topics(item['AI'].get('topics'))

    # 检查 AI 生成的所有字段
    generated_text = "\n\n".join(
        str(value).strip()
        for value in item.get("AI", {}).values()
        if value is not None and str(value).strip()
    )
    if generated_text and is_sensitive(generated_text):
        return None
    return item

def build_chain(model_name: str, *, test_one=False):
    kwargs = build_chat_openai_kwargs(
        model_name=model_name,
        base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        api_key=os.environ.get("OPENAI_API_KEY", ""),
    )
    effort = os.getenv("REASONING_EFFORT", "").strip()
    if effort:
        kwargs["reasoning_effort"] = effort
    if test_one:
        kwargs["max_retries"] = 0
    llm = ChatOpenAI(**kwargs).with_structured_output(Structure, method="function_calling")

    print('Connect to:', model_name, 'reasoning_effort:', effort or 'default', file=sys.stderr)
    
    prompt_template = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(system),
        HumanMessagePromptTemplate.from_template(template=template)
    ])

    return prompt_template | llm


def _legacy_process_all_items(data: List[Dict], model_name: str, language: str, max_workers: int) -> List[Dict]:
    """并行处理所有数据项"""
    chain = build_chain(model_name)
    print(
        f"AI batch: papers={len(data)}, workers={max_workers}, model={model_name}",
        file=sys.stderr,
    )
    
    # 使用线程池并行处理
    processed_data = [None] * len(data)  # 预分配结果列表
    processing_errors = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_idx = {
            executor.submit(process_single_item, chain, item, language): idx
            for idx, item in enumerate(data)
        }
        
        # 使用tqdm显示进度
        for future in tqdm(
            as_completed(future_to_idx),
            total=len(data),
            desc="Processing items"
        ):
            idx = future_to_idx[future]
            try:
                result = future.result()
                processed_data[idx] = result
            except Exception as e:
                paper_id = data[idx].get("id", f"index-{idx}")
                message = f"{paper_id}: {type(e).__name__}: {e}"
                print(
                    f"Item at index {idx} generated an exception: {message}",
                    file=sys.stderr,
                )
                processing_errors.append(message)

    raise_if_processing_failed(processing_errors)
    
    return processed_data

def _legacy_main():
    args = parse_args()
    model_name = os.environ.get("MODEL_NAME") or "gpt-4o-mini"
    language = os.environ.get("LANGUAGE") or "Chinese"

    if args.test_one:
        with open(args.data, encoding="utf-8") as f:
            paper = json.loads(next(line for line in f if line.strip()))
        print(f"Testing one paper: {paper['id']} | {paper['title']}")
        result = process_single_item(build_chain(model_name, test_one=True), paper,
                                     language, test_one=True)
        if result is None:
            raise RuntimeError("Test paper was filtered; no result to verify")
        print(json.dumps({"id": result["id"], "AI": result["AI"]}, ensure_ascii=False))
        return

    # 检查并删除目标文件
    target_file = args.data.replace('.jsonl', f'_AI_enhanced_{language}.jsonl')
    if os.path.exists(target_file):
        os.remove(target_file)
        print(f'Removed existing file: {target_file}', file=sys.stderr)

    # 读取数据
    data = []
    with open(args.data, "r") as f:
        for line in f:
            data.append(json.loads(line))

    # 去重
    seen_ids = set()
    unique_data = []
    for item in data:
        if item['id'] not in seen_ids:
            seen_ids.add(item['id'])
            unique_data.append(item)

    data = unique_data
    print('Open:', args.data, file=sys.stderr)
    
    # 并行处理所有数据
    processed_data = process_all_items(
        data,
        model_name,
        language,
        args.max_workers
    )
    
    # 保存结果
    with open(target_file, "w") as f:
        for item in processed_data:
            if item is not None:
                f.write(json.dumps(item) + "\n")

def _load_checkpoint(path: str) -> Dict[str, Dict]:
    """Load valid checkpoint records keyed by paper ID."""
    records: Dict[str, Dict] = {}
    if not path or not os.path.exists(path):
        return records
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                print(
                    f"Ignoring malformed checkpoint line {line_number}: {error}",
                    file=sys.stderr,
                )
                continue
            paper_id = record.get("id") if isinstance(record, dict) else None
            if paper_id:
                records[str(paper_id)] = record
    return records


def process_all_items(
    data: List[Dict],
    model_name: str,
    language: str,
    max_workers: int,
    *,
    checkpoint_file: str | None = None,
    checkpoint: Mapping[str, Dict] | None = None,
) -> List[Dict]:
    """Process pending papers and append each successful result to a checkpoint."""
    chain = build_chain(model_name)
    checkpoint = checkpoint or {}
    processed_data = [checkpoint.get(str(item.get("id"))) for item in data]
    pending = [
        (idx, item)
        for idx, item in enumerate(data)
        if processed_data[idx] is None
    ]
    print(
        f"AI batch: papers={len(data)}, pending={len(pending)}, "
        f"workers={max_workers}, model={model_name}",
        file=sys.stderr,
    )
    if not pending:
        return processed_data

    processing_errors = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(process_single_item, chain, item, language): idx
            for idx, item in pending
        }
        for future in tqdm(
            as_completed(future_to_idx),
            total=len(pending),
            desc="Processing items",
        ):
            idx = future_to_idx[future]
            try:
                result = future.result()
                processed_data[idx] = result
                if result is not None and checkpoint_file:
                    with open(checkpoint_file, "a", encoding="utf-8") as handle:
                        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                        handle.flush()
            except Exception as error:
                paper_id = data[idx].get("id", f"index-{idx}")
                message = f"{paper_id}: {type(error).__name__}: {error}"
                print(
                    f"Item at index {idx} generated an exception: {message}",
                    file=sys.stderr,
                )
                processing_errors.append(message)
    raise_if_processing_failed(processing_errors)
    return processed_data


def main():
    args = parse_args()
    model_name = os.environ.get("MODEL_NAME") or "gpt-4o-mini"
    language = os.environ.get("LANGUAGE") or "Chinese"

    if args.test_one or args.test_count is not None:
        if args.test_count is not None and args.test_count < 1:
            raise ValueError("--test-count must be at least 1")
        with open(args.data, encoding="utf-8") as handle:
            papers = [json.loads(line) for line in handle if line.strip()]
        if args.paper_id:
            papers = [paper for paper in papers if str(paper.get("id")) == args.paper_id]
            if not papers:
                raise ValueError(f"Paper ID not found: {args.paper_id}")
        papers = papers[: args.test_count or 1]
        chain = build_chain(model_name, test_one=True)
        results = []
        for paper in papers:
            print(f"Testing paper: {paper['id']} | {paper['title']}")
            result = process_single_item(chain, paper, language, test_one=True)
            if result is None:
                raise RuntimeError(f"Test paper was filtered: {paper['id']}")
            results.append({"id": result["id"], "AI": result["AI"]})
        print(json.dumps(results[0] if len(results) == 1 else results, ensure_ascii=False))
        return

    target_file = args.data.replace(".jsonl", f"_AI_enhanced_{language}.jsonl")
    checkpoint = _load_checkpoint(target_file)
    if checkpoint:
        print(f"Resuming from checkpoint: {target_file}", file=sys.stderr)

    data = []
    with open(args.data, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                data.append(json.loads(line))

    seen_ids = set()
    unique_data = []
    for item in data:
        if item["id"] not in seen_ids:
            seen_ids.add(item["id"])
            unique_data.append(item)
    data = unique_data
    print("Open:", args.data, file=sys.stderr)
    processed_data = process_all_items(
        data,
        model_name,
        language,
        args.max_workers,
        checkpoint_file=target_file,
        checkpoint=checkpoint,
    )

    temp_file = f"{target_file}.tmp"
    with open(temp_file, "w", encoding="utf-8") as handle:
        for item in processed_data:
            if item is not None:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(temp_file, target_file)


if __name__ == "__main__":
    main()
