"""语义分区：默认模板、查询特征、路由公式、SOAR 启发的多分区归属与 K-Means。

本模块只包含纯函数（不访问数据库），便于对照实验与单元测试。

路由公式（与 manager.py 实现保持一致）::

    S(q, p) = cos(q, μ_p)
              + W_KEYWORD * keyword_match
              + W_ENTITY  * entity_match
              + W_FILE    * file_match
              + W_ERROR   * error_match

    keyword_match = |Q_keywords ∩ P_keywords| / max(1, |Q_keywords|)
    entity_match / file_match / error_match 同理。

- μ_p：分区中心 = 该分区全部成员（主分区 + spill）向量的归一化均值；
- 仅保留 S >= route_threshold 的分区，按得分降序取 Top-K（默认 3）；
- 空分区没有中心向量，只靠关键词/实体/文件/错误码匹配。

SOAR 启发的 spill 公式（简化版，见 ``select_spill_partitions``）::

    sim_j      = cos(x, c_j)                       # 候选中心相似度，必须 >= spill_min_similarity
    r_p = x - c_p,  r_j = x - c_j
    orth_j     = 1 - |cos(r_p, r_j)|               # 接近 1 表示备选残差与主残差接近正交
    spill_j    = (1 - alpha) * sim_j + alpha * orth_j

取 spill_j 最高的至多 S 个副分区。S=0 或 spill_enabled=false 时关闭。
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .embedding import cosine_similarity

# 路由权重（与设计文档 5.2 一致）
W_KEYWORD = 0.22
W_ENTITY = 0.12
W_FILE = 0.20
W_ERROR = 0.15

DEFAULT_ROUTE_THRESHOLD = 0.10
DEFAULT_SPILL_ALPHA = 0.35
DEFAULT_SPILL_MIN_SIMILARITY = 0.22

# ---- 默认分区模板（面向研发团队，支持多级 parent）----

DEFAULT_PARTITION_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "id": "project_knowledge",
        "name": "项目知识",
        "description": "项目级架构、接口、依赖与版本变更知识",
        "parent_id": None,
        "keywords": ["项目知识"],
        "routable": 0,
        "is_system": 1,
    },
    {
        "id": "project_architecture",
        "name": "架构与接口",
        "description": "系统架构、模块边界、接口契约、依赖与目录结构",
        "parent_id": "project_knowledge",
        "keywords": ["架构", "接口", "API", "依赖", "模块", "设计", "项目概览", "目录结构", "数据流", "architecture"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "project_version",
        "name": "版本与变更",
        "description": "版本升级、配置变更、发布与回滚记录",
        "parent_id": "project_knowledge",
        "keywords": ["版本", "升级", "变更", "发布", "回滚", "release", "upgrade", "version", "changelog", "配置变更", "兼容性"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "engineering_experience",
        "name": "研发经验",
        "description": "故障排查、性能优化、测试验证等可复用研发经验",
        "parent_id": None,
        "keywords": ["研发经验"],
        "routable": 0,
        "is_system": 1,
    },
    {
        "id": "incident_troubleshooting",
        "name": "故障排查",
        "description": "故障现象、报错、根因分析、修复方案与问题复盘",
        "parent_id": "engineering_experience",
        "keywords": ["故障", "排查", "报错", "错误", "异常", "根因", "修复", "问题", "原因", "bug", "error", "crash", "traceback", "回归"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "performance_optimization",
        "name": "性能优化",
        "description": "延迟、吞吐、推理性能与资源利用率的优化经验",
        "parent_id": "engineering_experience",
        "keywords": ["性能", "延迟", "耗时", "首字延迟", "TTFT", "TPOT", "吞吐", "优化", "瓶颈", "退化", "增长", "latency", "throughput", "prefill", "decode"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "kv_cache",
        "name": "KV Cache",
        "description": "KV Cache 占用、分配、驱逐、分页与前缀共享",
        "parent_id": "engineering_experience",
        "keywords": ["KV Cache", "KV", "缓存", "缓存块", "驱逐", "显存", "PagedAttention", "block", "前缀", "命中率", "TTFT", "首字延迟", "prefix_cache"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "prefix_caching",
        "name": "前缀缓存",
        "description": "Prefix Caching、提示词模板与公共前缀命中率",
        "parent_id": "engineering_experience",
        "keywords": ["Prefix Caching", "前缀缓存", "前缀", "命中率", "提示词模板", "prompt template", "公共前缀", "system prompt", "TTFT", "首字延迟", "prefix caching"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "request_scheduling",
        "name": "请求调度",
        "description": "请求排队、批处理、并发与调度器参数",
        "parent_id": "engineering_experience",
        "keywords": ["请求调度", "调度", "排队", "批处理", "并发", "batch", "batching", "continuous batching", "scheduler", "max_num_seqs", "请求队列", "排队时延"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "testing_validation",
        "name": "测试验证",
        "description": "测试、压测、基线与对照实验方法",
        "parent_id": "engineering_experience",
        "keywords": ["测试", "压测", "验证", "基准", "基线", "benchmark", "test", "回归测试", "历史性能", "对照实验", "pytest", "指标复现", "TTFT"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "gpu_communication",
        "name": "GPU 通信",
        "description": "GPU 跨卡通信、NCCL、拓扑与集合通信",
        "parent_id": "engineering_experience",
        "keywords": ["GPU 通信", "GPU", "NCCL", "跨卡", "通信", "拓扑", "NVLink", "RDMA", "集合通信", "allreduce", "P2P"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "operator_optimization",
        "name": "算子优化",
        "description": "算子、CUDA/Triton kernel 与注意力计算优化",
        "parent_id": "engineering_experience",
        "keywords": ["算子", "kernel", "CUDA", "Triton", "融合", "FlashAttention", "attention", "计算优化"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "runtime_environment",
        "name": "运行环境",
        "description": "硬件、集群、软件版本等运行环境信息",
        "parent_id": None,
        "keywords": ["运行环境"],
        "routable": 0,
        "is_system": 1,
    },
    {
        "id": "hardware_cluster",
        "name": "硬件与集群",
        "description": "GPU 型号、节点、集群拓扑与硬件配置",
        "parent_id": "runtime_environment",
        "keywords": ["硬件", "集群", "GPU 型号", "H100", "A100", "H800", "显存容量", "节点", "网络拓扑"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "software_versions",
        "name": "软件版本",
        "description": "CUDA、PyTorch、驱动、镜像等软件版本矩阵",
        "parent_id": "runtime_environment",
        "keywords": ["软件版本", "CUDA 版本", "PyTorch", "驱动", "镜像", "依赖版本", "框架版本", "容器"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "user_preferences",
        "name": "用户偏好",
        "description": "用户编码规范、输出偏好与协作习惯",
        "parent_id": None,
        "keywords": ["用户偏好"],
        "routable": 0,
        "is_system": 1,
    },
    {
        "id": "coding_standards",
        "name": "编码规范",
        "description": "代码风格、命名约定、输出偏好与协作习惯",
        "parent_id": "user_preferences",
        "keywords": ["编码规范", "规范", "风格", "命名", "偏好", "约定", "格式", "习惯", "输出格式", "代码审查", "用户偏好"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "other_domains",
        "name": "其他领域",
        "description": "与推理框架无直接关系的业务领域知识",
        "parent_id": None,
        "keywords": ["其他领域"],
        "routable": 0,
        "is_system": 1,
    },
    {
        "id": "frontend_development",
        "name": "前端开发",
        "description": "前端框架、页面、组件与浏览器相关问题",
        "parent_id": "other_domains",
        "keywords": ["前端", "React", "Vue", "TypeScript", "JavaScript", "CSS", "页面", "浏览器", "组件", "DOM"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "database_design",
        "name": "数据库设计",
        "description": "数据库表结构、SQL、索引、事务与查询优化",
        "parent_id": "other_domains",
        "keywords": ["数据库", "SQL", "索引", "事务", "表结构", "PostgreSQL", "MySQL", "查询优化", "schema"],
        "routable": 1,
        "is_system": 1,
    },
    {
        "id": "inbox",
        "name": "待整理",
        "description": "无法自动归入已知主题的记录暂存区（不参与语义路由）",
        "parent_id": None,
        "keywords": [],
        "routable": 0,
        "is_system": 1,
    },
)

SYSTEM_PARTITION_IDS = frozenset(p["id"] for p in DEFAULT_PARTITION_TEMPLATES)


def default_partition_templates() -> list[dict[str, Any]]:
    """返回模板副本，避免调用方修改模块常量。"""
    return [
        {**item, "keywords": list(item["keywords"])}
        for item in DEFAULT_PARTITION_TEMPLATES
    ]


# ---- 查询特征抽取 ----

_STOPWORDS = frozenset(
    """
    a an the and or of to in on at for with from by as is are was were be been being am
    do does did done have has had having this that these those it its i me my we our you your
    he she they them their can could should would may might must will shall
    how what why when where which who whom please help need want about into over under
    after before during while recent recently last latest new analysis analyze analyse
    """.split()
)

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
_CJK_RE = re.compile(r"[㐀-䶿一-鿿぀-ヿ가-힯]")
_CJK_CHUNK_RE = re.compile(r"[㐀-䶿一-鿿]{2,}")
_ENTITY_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")
_FILE_RE = re.compile(
    r"""(?x)
    (?:
        (?:[A-Za-z]:)?[\\/]?(?:[\w.\-]+[\\/])+[\w.\-]+
      | \b[\w.\-]+\.(?:py|pyi|rs|go|ts|tsx|js|jsx|mjs|cjs|java|kt|cpp|cc|cxx|h|hpp|c|md|json|jsonl|
                         yaml|yml|toml|ini|cfg|conf|sh|bash|ps1|sql|html|css|scss|vue|proto|txt|log|csv)\b
    )
    """
)
_ERROR_CODE_RE = re.compile(
    r"\b(?:[A-Z]{2,10}[-_]\d{2,6}|(?:HTTP|CUDA|NCCL|OOM|ERR|E)\d{2,5}|(?:CUDA|NCCL)[-_]?(?:OOM|ERROR|TIMEOUT))\b"
)
_VERSION_RE = re.compile(r"(?<![A-Za-z0-9])v?(\d+\.\d+(?:\.\d+)?(?:-[A-Za-z0-9.]+)?)(?![A-Za-z0-9])")
_VERSION_INTENT_RE = re.compile(r"(升级|版本|变更|发布|回滚|version|upgrade|release|changelog|downgrade)", re.IGNORECASE)


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").lower()


def _split_phrase_terms(phrase: str) -> tuple[set[str], set[str]]:
    """把短语拆成 (英文/标识符词项, 中文词块)。"""
    text = str(phrase or "")
    ascii_terms: set[str] = set()
    for tok in _ASCII_TOKEN_RE.findall(normalize_text(text)):
        if len(tok) >= 2 and tok not in _STOPWORDS and not tok.isdigit():
            ascii_terms.add(tok)
    cjk_terms = set(_CJK_CHUNK_RE.findall(unicodedata.normalize("NFKC", text)))
    return ascii_terms, cjk_terms


def _entity_like(text: str) -> set[str]:
    """识别缩写/驼峰实体：TTFT、KV、GPU、vLLM、BGE-M3、NCCL 等。"""
    result: set[str] = set()
    for match in _ENTITY_TOKEN_RE.findall(unicodedata.normalize("NFKC", text or "")):
        upper = sum(1 for ch in match if ch.isupper())
        has_inner_upper = any(ch.isupper() for ch in match[1:])
        if upper >= 2 or has_inner_upper:
            norm = match.lower().replace("_", "-")
            if norm not in _STOPWORDS:
                result.add(norm)
    return result


def build_lexicon(partition_meta: Iterable[Mapping[str, Any]]) -> set[str]:
    """从所有分区的名称和关键词收集中文词项，用于查询分词（无第三方分词器）。"""
    lexicon: set[str] = set()
    for part in partition_meta:
        texts: list[str] = [str(part.get("name") or "")]
        for kw in part.get("keywords") or []:
            texts.append(str(kw))
        for text in texts:
            for chunk in _CJK_CHUNK_RE.findall(unicodedata.normalize("NFKC", text)):
                if len(chunk) >= 2:
                    lexicon.add(chunk)
    return lexicon


@dataclass
class QueryFeatures:
    raw: str
    normalized: str
    tokens: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    error_codes: list[str] = field(default_factory=list)
    versions: list[str] = field(default_factory=list)
    version_intent: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "keywords": self.keywords,
            "entities": self.entities,
            "files": self.files,
            "error_codes": self.error_codes,
            "versions": self.versions,
            "version_intent": self.version_intent,
        }


def extract_versions(text: str) -> list[str]:
    """抽取 ``v1.2`` / ``0.9.0`` 形式的版本号（小写、去重、保持出现顺序）。"""
    versions: list[str] = []
    for match in _VERSION_RE.findall(str(text or "")):
        v = match.lower()
        if v not in versions:
            versions.append(v)
    return versions


def extract_query_features(text: str, lexicon: Iterable[str] = ()) -> QueryFeatures:
    """抽取查询的结构化特征，用于分区路由、精排与版本匹配。"""
    raw = str(text or "")
    normalized = normalize_text(raw)
    tokens: list[str] = []
    for tok in _ASCII_TOKEN_RE.findall(normalized):
        if len(tok) < 2 or tok in _STOPWORDS or tok.isdigit():
            continue
        if tok not in tokens:
            tokens.append(tok)

    keyword_terms: list[str] = list(tokens)
    for term in sorted(set(lexicon), key=lambda s: (-len(s), s)):
        if term and normalize_text(term) in normalized and term not in keyword_terms:
            keyword_terms.append(term)

    entities = sorted(_entity_like(raw))
    files: list[str] = []
    for match in _FILE_RE.findall(raw):
        path = normalize_text(match).replace("\\", "/")
        for candidate in (path, path.rsplit("/", 1)[-1]):
            if candidate and candidate not in files:
                files.append(candidate)
    errors: list[str] = []
    for match in _ERROR_CODE_RE.findall(raw.upper()):
        code = match.upper().replace("_", "-")
        if code not in errors:
            errors.append(code)
    # 同时抽取小写/驼峰语境里的已知错误码，如 "CUDA OOM" 已由上面的 upper 覆盖。
    versions = extract_versions(raw)
    return QueryFeatures(
        raw=raw,
        normalized=normalized,
        tokens=tokens,
        keywords=keyword_terms,
        entities=entities,
        files=files,
        error_codes=errors,
        versions=versions,
        version_intent=bool(_VERSION_INTENT_RE.search(raw)),
    )


def build_partition_profile(
    partition: Mapping[str, Any],
    member_metadata: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """构造分区侧匹配档案：关键词、实体、文件、错误码集合。"""
    keywords: set[str] = set()
    entities: set[str] = set()
    files: set[str] = set()
    errors: set[str] = set()
    phrases: list[str] = []
    for key in ("name", "description"):
        if partition.get(key):
            phrases.append(str(partition[key]))
    raw_kw = partition.get("keywords") or []
    if isinstance(raw_kw, str):
        try:
            import json

            raw_kw = json.loads(raw_kw)
        except Exception:
            raw_kw = [raw_kw]
    for kw in raw_kw:
        phrases.append(str(kw))
    for phrase in phrases:
        ascii_terms, cjk_terms = _split_phrase_terms(phrase)
        keywords |= ascii_terms
        keywords |= cjk_terms
        entities |= _entity_like(phrase)
        # 关键词本身形如错误码时，也进入错误码档案。
        for code in _ERROR_CODE_RE.findall(unicodedata.normalize("NFKC", phrase).upper()):
            errors.add(code.upper().replace("_", "-"))

    for meta in member_metadata:
        for tag in meta.get("tags") or []:
            ascii_terms, cjk_terms = _split_phrase_terms(str(tag))
            keywords |= ascii_terms | cjk_terms
        for ent in meta.get("entities") or []:
            ent_norm = normalize_text(str(ent)).replace("_", "-")
            if ent_norm:
                entities.add(ent_norm)
                if len(ent_norm) >= 2 and ent_norm not in _STOPWORDS:
                    keywords.add(ent_norm)
        for fp in meta.get("files") or []:
            path = normalize_text(str(fp)).replace("\\", "/").strip()
            if path:
                files.add(path)
                files.add(path.rsplit("/", 1)[-1])
        for code in meta.get("error_codes") or []:
            code_norm = str(code).upper().replace("_", "-").strip()
            if code_norm:
                errors.add(code_norm)
    return {"keywords": keywords, "entities": entities, "files": files, "errors": errors}


def _file_matches(query_files: Sequence[str], profile_files: set[str]) -> int:
    if not query_files or not profile_files:
        return 0
    full_paths = {f for f in profile_files if "/" in f}
    basenames = {f.rsplit("/", 1)[-1] for f in profile_files}
    hits = 0
    for qf in query_files:
        q = normalize_text(qf).replace("\\", "/")
        q_base = q.rsplit("/", 1)[-1]
        matched = q in profile_files or q_base in basenames
        if not matched and "/" in q:
            matched = any(p.endswith("/" + q) or q.endswith("/" + p) for p in full_paths)
        if matched:
            hits += 1
    return hits


def score_partition(
    partition: Mapping[str, Any],
    profile: Mapping[str, Any],
    center: Sequence[float] | None,
    query_vector: Sequence[float] | None,
    features: QueryFeatures,
) -> dict[str, Any]:
    """计算单个分区的路由得分与可解释分项。"""
    cosine = cosine_similarity(query_vector or [], center or [])
    q_kw = set(features.keywords)
    kw = len(q_kw & profile["keywords"]) / len(q_kw) if q_kw else 0.0
    q_ent = set(features.entities)
    ent = len(q_ent & profile["entities"]) / len(q_ent) if q_ent else 0.0
    q_files = list(features.files)
    file_score = _file_matches(q_files, profile["files"]) / len(q_files) if q_files else 0.0
    q_err = {e.upper().replace("_", "-") for e in features.error_codes}
    err = len(q_err & profile["errors"]) / len(q_err) if q_err else 0.0

    score = (
        cosine
        + W_KEYWORD * kw
        + W_ENTITY * ent
        + W_FILE * file_score
        + W_ERROR * err
    )
    return {
        "partition_id": partition["id"],
        "name": partition.get("name", partition["id"]),
        "parent_id": partition.get("parent_id"),
        "score": round(score, 6),
        "cosine": round(cosine, 6),
        "keyword_score": round(kw, 6),
        "entity_score": round(ent, 6),
        "file_score": round(file_score, 6),
        "error_score": round(err, 6),
        "has_center": bool(center),
    }


def route_partitions(
    partitions: Sequence[Mapping[str, Any]],
    profiles: Mapping[str, Mapping[str, Any]],
    centers: Mapping[str, Sequence[float] | None],
    query_vector: Sequence[float] | None,
    features: QueryFeatures,
    top_k: int = 3,
    threshold: float = DEFAULT_ROUTE_THRESHOLD,
) -> list[dict[str, Any]]:
    """对可路由分区打分并返回阈值以上的 Top-K。"""
    scored: list[dict[str, Any]] = []
    for part in partitions:
        if not int(part.get("routable", 1)):
            continue
        pid = part["id"]
        detail = score_partition(
            part,
            profiles.get(pid, {"keywords": set(), "entities": set(), "files": set(), "errors": set()}),
            centers.get(pid),
            query_vector,
            features,
        )
        if detail["score"] >= threshold:
            scored.append(detail)
    scored.sort(key=lambda item: (-item["score"], item["partition_id"]))
    return scored[: max(0, int(top_k))]


# ---- SOAR 启发的多分区归属 ----

def select_spill_partitions(
    vector: Sequence[float],
    primary_id: str,
    centers: Mapping[str, Sequence[float] | None],
    count: int = 1,
    min_similarity: float = DEFAULT_SPILL_MIN_SIMILARITY,
    alpha: float = DEFAULT_SPILL_ALPHA,
) -> list[dict[str, Any]]:
    """为记录选择至多 ``count`` 个副分区（spill）。

    副分区候选必须 ``cos(x, c_j) >= min_similarity``；排序分数同时考虑与候选中心的
    相似度、以及备选残差 ``x - c_j`` 与主残差 ``x - c_p`` 的正交程度，减少两个入口
    同时漏检边界记录的概率。
    """
    if count <= 0 or len(vector) == 0 or primary_id not in centers:
        return []
    primary_center = centers.get(primary_id)
    if not primary_center or len(primary_center) != len(vector):
        return []
    residual_p = _sub(vector, primary_center)
    norm_p = _norm(residual_p)
    candidates: list[dict[str, Any]] = []
    for pid, center in centers.items():
        if pid == primary_id or not center or len(center) != len(vector):
            continue
        sim = cosine_similarity(vector, center)
        if sim < min_similarity:
            continue
        residual_j = _sub(vector, center)
        norm_j = _norm(residual_j)
        if norm_p <= 1e-12 or norm_j <= 1e-12:
            orth = 0.0
        else:
            orth = 1.0 - abs(cosine_similarity(residual_p, residual_j))
        orth = max(0.0, min(1.0, orth))
        spill_score = (1.0 - alpha) * max(0.0, sim) + alpha * orth
        candidates.append(
            {
                "partition_id": pid,
                "similarity": round(sim, 6),
                "residual_orthogonality": round(orth, 6),
                "spill_score": round(spill_score, 6),
            }
        )
    candidates.sort(key=lambda item: (-item["spill_score"], -item["similarity"], item["partition_id"]))
    return candidates[: int(count)]


def _sub(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [x - y for x, y in zip(a, b)]


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize_vector(v: Sequence[float]) -> list[float]:
    n = _norm(v)
    if n <= 1e-12:
        return [0.0 for _ in v]
    return [float(x) / n for x in v]


def mean_vector(vectors: Sequence[Sequence[float]]) -> list[float] | None:
    """成员向量均值并 L2 归一化；无有效向量返回 None。"""
    valid = [list(map(float, v)) for v in vectors if v]
    if not valid:
        return None
    dim = len(valid[0])
    same = [v for v in valid if len(v) == dim]
    if not same:
        return None
    acc = [0.0] * dim
    for v in same:
        for i, x in enumerate(v):
            acc[i] += x
    n = len(same)
    return normalize_vector([x / n for x in acc])


# ---- 确定性 K-Means（可选动态聚类）----

def kmeans(
    vectors: Sequence[Sequence[float]],
    k: int,
    max_iter: int = 25,
    seed: int = 0,
) -> dict[str, Any]:
    """纯 Python 确定性 K-Means（余弦距离，K-Means++ 初始化）。

    输入向量按调用方给定顺序（应使用 content_hash/created_at/rowid 等稳定键排序，
    不能依赖随机记录 id）；相同输入、相同 seed 必然得到相同标签与中心。返回
    labels / centroids / inertia / iterations。
    """
    n = len(vectors)
    if n == 0:
        return {"labels": [], "centroids": [], "inertia": 0.0, "iterations": 0}
    data = [normalize_vector([float(x) for x in v]) for v in vectors]
    dim = len(data[0])
    if any(len(v) != dim for v in data):
        raise ValueError("kmeans 输入向量维度不一致")
    k_eff = max(1, min(int(k), n))
    rng = random.Random(int(seed))

    # K-Means++：第一个中心随机（受 seed 控制），后续按 D^2 采样。
    centers: list[list[float]] = [list(data[rng.randrange(n)])]
    while len(centers) < k_eff:
        dists: list[float] = []
        for vec in data:
            best_sim = max(cosine_similarity(vec, c) for c in centers)
            dists.append(max(0.0, 1.0 - best_sim) ** 2)
        total = sum(dists)
        if total <= 1e-15:
            # 所有点与已有中心重合：取尚未选为种子的最小下标，保证确定性。
            remaining = [i for i in range(n) if all(cosine_similarity(data[i], c) < 1.0 - 1e-12 for c in centers)]
            pick = remaining[0] if remaining else len(centers) % n
        else:
            threshold = rng.random() * total
            acc = 0.0
            pick = n - 1
            for idx, d in enumerate(dists):
                acc += d
                if acc >= threshold:
                    pick = idx
                    break
        centers.append(list(data[pick]))

    labels = [-1] * n
    iterations = 0
    for iteration in range(1, max_iter + 1):
        iterations = iteration
        changed = False
        for i, vec in enumerate(data):
            best_idx = 0
            best_dist = 2.0
            for c_idx, center in enumerate(centers):
                dist = 1.0 - cosine_similarity(vec, center)
                if dist < best_dist - 1e-12:
                    best_dist = dist
                    best_idx = c_idx
            if labels[i] != best_idx:
                labels[i] = best_idx
                changed = True

        new_centers: list[list[float]] = []
        for c_idx in range(k_eff):
            members = [data[i] for i, lab in enumerate(labels) if lab == c_idx]
            if members:
                new_centers.append(mean_vector(members) or list(centers[c_idx]))
            else:
                # 空簇：从当前最远点借一个样本，避免中心退化。
                far_i = max(range(n), key=lambda i: (1.0 - cosine_similarity(data[i], centers[labels[i]]), -i))
                labels[far_i] = c_idx
                new_centers.append(list(data[far_i]))
                changed = True
        centers = new_centers
        if not changed:
            break

    inertia = 0.0
    for i, vec in enumerate(data):
        inertia += max(0.0, 1.0 - cosine_similarity(vec, centers[labels[i]]))
    return {
        "labels": labels,
        "centroids": centers,
        "inertia": round(inertia, 6),
        "iterations": iterations,
    }


def suggest_cluster_count(n: int) -> int:
    """默认聚类数：ceil(sqrt(n/2))，至少 2（n>=2 时），不超过 n。"""
    if n <= 1:
        return max(1, n)
    return max(2, min(n, int(math.ceil(math.sqrt(n / 2.0)))))


def slugify_partition_id(name: str, existing: Iterable[str] = ()) -> str:
    """由名称生成合法分区 ID；纯中文名称退化为 p_<hash>。"""
    normalized = unicodedata.normalize("NFKC", name or "").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    if not slug:
        import hashlib

        slug = "p_" + hashlib.blake2b(normalized.encode("utf-8"), digest_size=4).hexdigest()
    if not re.match(r"^[a-z]", slug):
        slug = "p_" + slug
    slug = slug[:48]
    existing_set = set(existing)
    base = slug
    idx = 2
    while slug in existing_set:
        suffix = f"_{idx}"
        slug = base[: 48 - len(suffix)] + suffix
        idx += 1
    return slug
